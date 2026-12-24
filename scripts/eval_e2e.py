"""Uçtan uca karşılaştırma (H4): bizim sistem (klasik aday + hafif CNN) ve YOLO.

Her iki sistem de aynı kurallarla ölçülür. Bir drone tespiti, bir drone etiketiyle
şu durumda eşleşir: IoU > 0,1, ya da bir kutunun merkezi diğerinin içinde ve uzun
kenar oranı <= 4 (aday değerlendirmesindeki kural). Ayrıca IoU >= 0,5 ile katı
eşleşme de raporlanır.

Değerlendirme kümeleri:
  dut      : DUT tespit test görüntüleri (bağımsız görüntüler) -> drone duyarlılığı (boyuta göre), görüntü başına yanlış alarm
  fbd      : FBD-SV-2024 test videoları (drone yok, kuş var)  -> drone yanlış alarmı; kuş kaynaklı olanlar ayrıca
  mendeley : Mendeley test görüntüleri                         -> drone duyarlılığı, kuşa verilen drone alarmı

Örnekler:
  python scripts/eval_e2e.py --system ours --sets dut fbd mendeley
  python scripts/eval_e2e.py --system yolo --weights runs/yolo/yolo11n/weights/best.pt --sets dut fbd mendeley
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drone.boxes import iou  # noqa: E402
from drone.datasets import dut_detection, fbd_frames  # noqa: E402
from drone.evaluate import SIZE_BINS, is_hit, size_bin  # noqa: E402
from make_mendeley_crops import MEND_DIR, read_yolo  # noqa: E402


# ------------------------------------------------------------------ sistemler

class OursSystem:
    def __init__(self, run, backend, threshold, threads, merge_pad=0.5, motion_min=None, overrides=(), config=None):
        from drone.detector import Detector

        config = Path(config) if config else ROOT / "configs" / "default.yaml"
        cfg = yaml.safe_load(open(config, encoding="utf-8"))
        for it in overrides:  # ayar üzerine yaz: bolum.anahtar=deger
            key, val = it.split("=", 1)
            *path, last = key.split(".")
            d = cfg
            for k in path:
                d = d[k]
            d[last] = yaml.safe_load(val)
        self.det = Detector(cfg, run, backend, "cpu", threads, threshold, merge_pad, motion_min)
        extra = f", hareket oranı ≥ {motion_min}" if motion_min is not None else ""
        extra += "".join(f", {o}" for o in overrides)
        extra += f", {config.name}" if config.name != "default.yaml" else ""
        self.name = f"bizim ({Path(run).name}, eşik {threshold}, birleştirme {merge_pad}{extra})"

    def reset(self):
        self.det.reset()

    def __call__(self, frame):
        dets, _, _ = self.det(frame)
        return [(d.box, d.prob) for d in dets]


class YoloSystem:
    def __init__(self, weights, conf, device, imgsz=640):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf, self.device, self.imgsz = conf, device, imgsz
        self.name = f"YOLO ({Path(weights).parent.parent.name}, conf {conf})"

    def reset(self):
        pass

    def __call__(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if int(c) == 0:  # drone
                out.append(((int(x1), int(y1), int(x2 - x1), int(y2 - y1)), float(s)))
        return out


class HybridSystem:
    """Melez: bizim sistem + YOLO11n (src/drone/hybrid.py:fuse)."""

    def __init__(self, ours, weights, conf, device, ours_only_min=None, static="", flock="", night="", imgsz=640, cond_spec="", bird_margin=None, max_area=None, yolo2="", gate="", second_look=""):
        from drone.hybrid import (ConditionYolo, DualYolo, FlockFilter, LowConfGate, NightMoverFilter, StaticFilter,
                                  YoloDetector)
        self.ours, self.ours_only_min = ours, ours_only_min
        self.yolo = (ConditionYolo(weights, cond_spec, conf, device, imgsz) if cond_spec
                     else YoloDetector(weights, conf, device, imgsz, bird_margin, max_area))
        self.yolo = DualYolo.from_spec(self.yolo, yolo2, device)  # kutu sınırı yalnız birinci (1280) modelde
        self.static = StaticFilter.from_spec(static)
        self.gate = LowConfGate.from_spec(gate)
        from drone.second_look import SecondLook, yolo_look
        self.look = SecondLook.from_spec(second_look, yolo_look(self.yolo))
        self.flock = FlockFilter.from_spec(flock)
        self.night = NightMoverFilter.from_spec(night)
        self.name = (f"melez ({ours.name} + YOLO {Path(weights).parent.parent.name}, conf {conf}"
                     + (f", giriş {imgsz} px" if imgsz != 640 else "")
                     + (f", koşula göre YOLO {cond_spec}" if cond_spec else "")
                     + (f", kuş bastırma {bird_margin}" if bird_margin is not None else "")
                     + (f", en büyük kutu alanı {max_area}" if max_area is not None else "")
                     + (f", ikinci YOLO {yolo2}" if yolo2 else "")
                     + (f", yalnız bizim tespitte olasılık ≥ {ours_only_min}" if ours_only_min else "")
                     + (f", sabit nesne süzgeci {static}" if static else "")
                     + (f", sürü kuralı {flock}" if flock else "")
                     + (f", gece hareketli {night}" if night else "")
                     + (f", düşük güven kapısı {gate}" if gate else "")
                     + (f", ikinci bakış {second_look}" if second_look else "") + ")")

    def reset(self):
        self.ours.reset()
        if self.gate is not None:
            self.gate.reset()
        if self.look is not None:
            self.look.reset()
        if self.static is not None:
            self.static.reset()
        if self.flock is not None:
            self.flock.reset()
        if self.night is not None:
            self.night.reset()

    def __call__(self, frame):
        from drone.hybrid import fuse, ours_only_threshold
        ours = self.ours(frame)
        moving = getattr(self.ours.det.gen, "cam_moving", False)
        oom = ours_only_threshold(self.ours_only_min, moving)
        gen = self.ours.det.gen
        fused = fuse(ours, self.yolo(frame, gen.condition if gen.vis is not None else None), oom)
        if self.gate is not None:
            fused = self.gate(fused, frame.shape[0] * frame.shape[1], self.ours.det.box_activity)
        before = fused
        if self.static is not None:
            fused = self.static(fused, moving, self.ours.det.box_activity)
        if self.night is not None:
            fused = self.night(fused, getattr(self.ours.det, "weak_dets", []), oom, moving)
        if self.flock is not None:
            fused = self.flock(fused, self.ours.det.timings)
        if self.look is not None:
            fused = self.look(frame, fused, before)
        return [(b, s) for b, s, _ in fused]


class Temporal:
    """Herhangi bir sistemi zamansal doğrulama ile sar (yalnız videolarda anlamlı)."""

    def __init__(self, system, n, k):
        from drone.temporal import TemporalFilter

        self.system, self.f = system, TemporalFilter(n, k)
        self.name = f"{system.name} + zamansal {k}/{n}"

    def reset(self):
        self.system.reset()
        self.f.reset()

    def __call__(self, frame):
        return self.f(self.system(frame))


# ------------------------------------------------------------------ eşleştirme

def strict_hit(gt, boxes, thr=0.5):
    return any(iou(gt, b) >= thr for b in boxes)


class Meter:
    def __init__(self):
        self.hit = defaultdict(int)
        self.hit_strict = defaultdict(int)
        self.tot = defaultdict(int)
        self.fp = 0
        self.frames = 0
        self.dets = 0

    def update(self, drone_gts, dets):
        boxes = [d[0] for d in dets]
        self.frames += 1
        self.dets += len(boxes)
        for g in drone_gts:
            b = size_bin(g)
            self.tot[b] += 1
            self.hit[b] += is_hit(g, boxes)
            self.hit_strict[b] += strict_hit(g, boxes)
        self.fp += sum(1 for b in boxes if not is_hit(b, drone_gts))

    def recall_rows(self):
        rows = []
        for _, _, name in SIZE_BINS:
            if self.tot[name]:
                rows.append((name, self.tot[name], self.hit[name] / self.tot[name], self.hit_strict[name] / self.tot[name]))
        t = sum(self.tot.values())
        if t:
            rows.append(("toplam", t, sum(self.hit.values()) / t, sum(self.hit_strict.values()) / t))
        return rows


# ------------------------------------------------------------------ kümeler

def eval_dut(system, limit):
    m = Meter()
    items = list(dut_detection("test"))
    if limit:
        items = items[:: max(1, len(items) // limit)][:limit]
    for img, gts in items:
        system.reset()
        m.update(gts, system(cv2.imread(str(img))))
    return m


def eval_fbd(system, max_videos):
    """Drone olmayan kuş videoları: her drone tespiti yanlış alarmdır."""
    with open(ROOT / "data" / "crops" / "manifest.csv", newline="", encoding="utf-8") as f:
        videos = sorted({r["image"].rsplit("_", 1)[0] for r in csv.DictReader(f) if r["source"] == "fbd" and r["split"] == "test"})
    if max_videos:
        videos = videos[:max_videos]
    frames = alarms = bird_alarms = 0
    for v in videos:
        system.reset()
        for _, frame, birds in fbd_frames(v, "val", step=1):
            dets = system(frame)
            frames += 1
            alarms += len(dets)
            bird_alarms += sum(1 for b, _ in dets if is_hit(b, birds))
    return dict(videos=len(videos), frames=frames, alarms=alarms, bird_alarms=bird_alarms,
                alarms_per_min=alarms / (frames / 25 / 60), bird_alarms_per_min=bird_alarms / (frames / 25 / 60))


def eval_trk(system, videos, max_frames):
    """DUT takip videoları (sıralı kareler): drone duyarlılığı ve kare başına yanlış alarm."""
    from drone.datasets import dut_tracking

    m = Meter()
    for v in videos:
        system.reset()
        for i, (p, gts) in enumerate(dut_tracking(v)):
            if max_frames and i >= max_frames:
                break
            m.update(gts, system(cv2.imread(str(p))))
    return m


def eval_mendeley(system):
    with open(ROOT / "data" / "crops" / "manifest.csv", newline="", encoding="utf-8") as f:
        test = {r["image"].split("|")[0] for r in csv.DictReader(f) if r["source"] == "mendeley" and r["split"] == "test"}
    m = Meter()
    bird_imgs = bird_objs = bird_alarm_objs = 0
    for sub in ("valid", "test"):
        for img in sorted((MEND_DIR / sub / "images").glob("*.jpg")):
            name = f"mend_{sub}_{img.stem.replace(' ', '').replace('(', '_').replace(')', '')}"
            if name not in test:
                continue
            gts = read_yolo(MEND_DIR / sub / "labels" / (img.stem + ".txt"), 640, 640)
            system.reset()
            dets = system(cv2.imread(str(img)))
            if img.stem.startswith("D"):
                m.update(gts, dets)
            else:
                bird_imgs += 1
                bird_objs += len(gts)
                boxes = [d[0] for d in dets]
                bird_alarm_objs += sum(1 for g in gts if is_hit(g, boxes))
    return m, dict(bird_images=bird_imgs, birds=bird_objs, birds_called_drone=bird_alarm_objs,
                   bird_alarm_rate=bird_alarm_objs / max(bird_objs, 1))


def eval_antiuav(system, max_videos):
    """Anti-UAV RGB test videoları (scripts/make_antiuav_e2e.py): gece ve gündüz ayrı ölçülür."""
    meters = {"gece": Meter(), "gunduz": Meter()}
    dirs = sorted((ROOT / "data" / "e2e_antiuav").glob("*_*"))
    if max_videos:
        dirs = dirs[:max_videos]
    for d in dirs:
        labels = json.loads((d / "labels.json").read_text())
        m = meters[d.name.split("_", 1)[0]]
        system.reset()
        for i, gts in enumerate(labels):
            m.update([(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in gts], system(cv2.imread(str(d / f"{i:05d}.jpg"))))
    return meters


def eval_fred(system):
    """FRED kanonik test dizileri (data/yolo_gercek/images/test_fred): bağımsız görüntüler, koşula göre."""
    meters = defaultdict(Meter)
    for img in sorted((ROOT / "data" / "yolo_gercek" / "images" / "test_fred").glob("*.jpg")):
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        lab = ROOT / "data" / "yolo_gercek" / "labels" / "test_fred" / (img.stem + ".txt")
        gts = []
        for line in lab.read_text().splitlines():
            if line.strip():
                _, x, y, bw, bh = map(float, line.split())
                gts.append(((x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h))
        system.reset()
        meters[img.stem.split("_")[1]].update(gts, system(im))
    return meters


# ------------------------------------------------------------------ ana

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["ours", "yolo", "hybrid"], required=True)
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--backend", default="opencv")
    ap.add_argument("--threshold", type=float, default=0.5, help="bizim sistem: drone olasılık eşiği")
    ap.add_argument("--merge-pad", type=float, default=0.5, help="bizim sistem: yakın tespitleri birleştirme payı (<0 = kapalı)")
    ap.add_argument("--motion-min", type=float, default=-1,
                    help="bizim sistem: videoda hareket oranı eşiği (<0 = kapalı)")
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_hava_kus" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO güven eşiği")
    ap.add_argument("--yolo-imgsz", type=int, default=640, help="YOLO giriş boyutu (piksel, uzun kenar)")
    ap.add_argument("--bird-margin", type=float, default=None,
                    help="melez: aynı nesnede kuş güveni ≥ drone güveni - pay ise drone kutusunu at (boş = kapalı)")
    ap.add_argument("--yolo-cond", default="", help="melez: koşula göre YOLO ağırlığı, ör. yagis=yol,sis=yol (boş = kapalı)")
    ap.add_argument("--yolo2", default="", help="melez: ikinci YOLO, ağırlık:giriş:güven (boş = yok)")
    ap.add_argument("--max-area", type=float, default=None,
                    help="melez: kare alanına oranı bunu aşan YOLO drone kutularını at, ör. 0.2 (boş = kapalı)")
    ap.add_argument("--device", default="0", help="YOLO doğruluk ölçümünde cihaz (0 = GPU, cpu)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sets", nargs="+", default=["dut", "fbd", "mendeley"], help="dut fbd mendeley trk antiuav fred")
    ap.add_argument("--limit", type=int, default=0, help="dut: en fazla bu kadar görüntü")
    ap.add_argument("--max-videos", type=int, default=0, help="fbd, antiuav: en fazla bu kadar video")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ours-only-min", type=float, default=None,
                    help="melez: yalnız bizim sistemin bulduğu tespitler için en düşük CNN olasılığı")
    ap.add_argument("--config", default="", help="bizim sistem: ayar dosyası (boş = configs/default.yaml)")
    ap.add_argument("--set", action="append", default=[], help="bizim sistem: aday ayarı üzerine yaz, bolum.anahtar=deger")
    ap.add_argument("--flock", default="", help="melez: sürü kuralı, ör. det:4 ya da aday:5/5 (boş = kapalı)")
    ap.add_argument("--night-mover", default="", help="melez: gece yer değiştiren zayıf tespitler, ör. 25/5 (boş = kapalı)")
    ap.add_argument("--gate", default="", help="melez: düşük güven kapısı (src/drone/hybrid.py:LowConfGate), ör. iz:10+bizim:0.05")
    ap.add_argument("--second-look", default="", help="melez: izlenen hedef kaybolunca yakından ikinci bakış, kırpıntı:güven[:kare[:ardışık]], ör. 320:0.5 (boş = kapalı)")
    ap.add_argument("--static-filter", default="", help="melez: sabit nesne süzgeci pencere/en az görülme, ör. 25/5 (boş = kapalı)")
    ap.add_argument("--temporal", default="", help="zamansal doğrulama k/n, ör. 3/5 (yalnız video kümelerine uygulanır)")
    ap.add_argument("--trk-videos", default="video03,video05,video13,video16,video19,video20")
    ap.add_argument("--trk-max-frames", type=int, default=400)
    args = ap.parse_args()

    if args.system in ("ours", "hybrid"):
        system = OursSystem(args.run, args.backend, args.threshold, args.threads,
                            None if args.merge_pad < 0 else args.merge_pad,
                            None if args.motion_min < 0 else args.motion_min, args.set, args.config)
        if args.system == "hybrid":
            system = HybridSystem(system, args.weights, args.conf, args.device, args.ours_only_min, args.static_filter,
                                  args.flock, args.night_mover, args.yolo_imgsz, args.yolo_cond, args.bird_margin, args.max_area, args.yolo2,
                                  args.gate, args.second_look)
    else:
        system = YoloSystem(args.weights, args.conf, args.device, args.yolo_imgsz)
    video_system = system
    if args.temporal:
        k, n = (int(v) for v in args.temporal.split("/"))
        video_system = Temporal(system, n, k)
    lines, result = [f"# Uçtan uca: {video_system.name}", ""], {"system": video_system.name}
    t0 = time.time()

    def recall_table(title, m):
        lines.extend([f"## {title}", "", "| Boyut | Adet | Duyarlılık (gevşek) | Duyarlılık (IoU ≥ 0,5) |", "|---|---|---|---|"])
        for name, n, r, rs in m.recall_rows():
            lines.append(f"| {name} | {n} | {r:.3f} | {rs:.3f} |")
        lines.append(f"\nGörüntü başına yanlış alarm: {m.fp / max(m.frames, 1):.3f} ({m.fp} / {m.frames})\n")

    if "dut" in args.sets:
        m = eval_dut(system, args.limit)
        recall_table("DUT test (drone)", m)
        result["dut"] = dict(recall=m.recall_rows(), fp_per_image=m.fp / max(m.frames, 1))
    if "mendeley" in args.sets:
        m, b = eval_mendeley(system)
        recall_table("Mendeley test (drone görüntüleri)", m)
        lines.append(f"Kuş görüntüleri: {b['birds']} kuştan {b['birds_called_drone']} tanesine drone tespiti verildi "
                     f"(**{b['bird_alarm_rate']:.3f}**)\n")
        result["mendeley"] = dict(recall=m.recall_rows(), fp_per_image=m.fp / max(m.frames, 1), **b)
    if "trk" in args.sets:
        m = eval_trk(video_system, args.trk_videos.split(","), args.trk_max_frames)
        recall_table(f"DUT takip videoları ({args.trk_videos}, video başına ilk {args.trk_max_frames} kare)", m)
        result["trk"] = dict(recall=m.recall_rows(), fp_per_frame=m.fp / max(m.frames, 1))
    if "fbd" in args.sets:
        f = eval_fbd(video_system, args.max_videos)
        lines += ["## FBD-SV-2024 test videoları (drone yok)", "",
                  f"- {f['videos']} video, {f['frames']} kare (25 FPS ≈ {f['frames'] / 25 / 60:.1f} dk)",
                  f"- Toplam drone yanlış alarmı: {f['alarms']} (**{f['alarms_per_min']:.1f} / dk**)",
                  f"- Kuş kaynaklı (tespit bir kuşla eşleşiyor): {f['bird_alarms']} (**{f['bird_alarms_per_min']:.1f} / dk**)", ""]
        result["fbd"] = f
    if "antiuav" in args.sets:
        result["antiuav"] = {}
        for k, m in eval_antiuav(video_system, args.max_videos).items():
            recall_table(f"Anti-UAV RGB test videoları, {k} (video başına ilk 120 kare)", m)
            result["antiuav"][k] = dict(recall=m.recall_rows(), fp_per_frame=m.fp / max(m.frames, 1), frames=m.frames)
    if "fred" in args.sets:
        result["fred"] = {}
        for k, m in sorted(eval_fred(system).items()):
            recall_table(f"FRED test, {k} (bağımsız görüntüler)", m)
            result["fred"][k] = dict(recall=m.recall_rows(), fp_per_image=m.fp / max(m.frames, 1), frames=m.frames)
    lines.append(f"Süre: {time.time() - t0:.0f} sn")

    out = ROOT / "outputs" / "e2e"
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.system
    (out / f"{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    (out / f"{tag}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
