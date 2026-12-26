"""Kötü hava ve kamera kalitesi dayanıklılık testi: DUT takip videolarına yapay sis / gece / yağmur / kar
(src/drone/weather.py) ya da düşük kaliteli kamera bozulmaları (src/drone/camera.py) eklenir.

Her koşul ve şiddet için aynı kareler, aynı yer gerçeği ve aynı tohumla ölçülür:
  aday yakalama : drone'a eşleşen en az bir aday kutusu var mı (klasik aşama)
  duyarlılık    : son tespitler (hareket koşulu + zamansal doğrulama 3/5) drone'u buluyor mu
  yanlış alarm  : drone'a eşleşmeyen son tespitler, kare başına
Duyarlılık arka plana göre de ayrılır: sade (gökyüzü önünde) / karmaşık (bina, ağaç önünde); etiket temiz kareden.

Örnekler:
  python scripts/eval_weather.py --tag ours
  python scripts/eval_weather.py --config configs/weather.yaml --run models/cnn_hava --tag ours_hava
  python scripts/eval_weather.py --system yolo --tag yolo
  python scripts/eval_weather.py --kinds kamera --tag ours_kamera     # temiz + 5 bozulma x 3 şiddet + 2 profil
Çıktı: outputs/weather/<tag>.json ve .md
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.datasets import dut_tracking  # noqa: E402
from drone.evaluate import background_clutter, background_tag, is_hit  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402
from drone.camera import KINDS as CAM_KINDS, PROFILES as CAM_PROFILES, CameraSim  # noqa: E402
from drone.glass import KINDS as GLASS_KINDS, GlassSim  # noqa: E402
from drone.weather import KINDS, WeatherSim  # noqa: E402

OUT = ROOT / "outputs" / "weather"


class Ours:
    def __init__(self, args):
        from drone.detector import Detector
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
        if args.enhance:  # görüş iyileştirme (src/drone/visibility.py)
            cfg.setdefault("enhance", {})
            cfg["enhance"]["enabled"] = args.enhance != "off"
            if args.enhance != "off":
                cfg["enhance"]["mode"] = args.enhance
        for it in args.set or []:  # ayar üzerine yaz: bolum.anahtar=deger
            key, val = it.split("=", 1)
            *path, last = key.split(".")
            d = cfg
            for k in path:
                d = d[k]
            d[last] = yaml.safe_load(val)
        if args.night_threshold is not None:
            cfg.setdefault("enhance", {})["night_threshold"] = args.night_threshold
        self.det = Detector(cfg, args.run, "opencv", "cpu", args.threads, args.threshold, 0.5,
                            None if args.motion_min < 0 else args.motion_min)
        self.name = f"bizim ({Path(args.run).name}, {Path(args.config).name}, iyileştirme: {args.enhance or 'ayar'})"

    def reset(self):
        self.det.reset()

    def condition(self):
        return self.det.gen.condition

    def __call__(self, frame):
        dets, _, cands = self.det(frame)
        return [(d.box, d.prob) for d in dets], cands


class Hybrid:
    """Melez: bizim sistem + YOLO11n, tespitler src/drone/hybrid.py:fuse ile birleştirilir."""

    def __init__(self, args):
        from drone.hybrid import ConditionYolo, DualYolo, YoloDetector
        self.ours = Ours(args)
        cs = getattr(args, "yolo_cond", "")
        yargs = (args.weights, getattr(args, "yolo_conf", 0.25), args.device, getattr(args, "yolo_imgsz", 640))
        bm = getattr(args, "bird_margin", None)
        self.yolo = ConditionYolo(yargs[0], cs, *yargs[1:]) if cs else YoloDetector(*yargs, bird_margin=bm, max_area=getattr(args, "max_area", None))
        y2 = getattr(args, "yolo2", "")
        self.yolo = DualYolo.from_spec(self.yolo, y2, args.device)  # kutu sınırı yalnız birinci (1280) modelde
        self.ours_only_min = args.ours_only_min
        from drone.hybrid import FlockFilter, LowConfGate, NightMoverFilter, StaticFilter
        gt = getattr(args, "gate", "")
        self.gate = LowConfGate.from_spec(gt)
        from drone.second_look import SecondLook, yolo_look
        sl = getattr(args, "second_look", "")
        self.look = SecondLook.from_spec(sl, yolo_look(self.yolo))
        st = getattr(args, "static_filter", "")
        self.static = StaticFilter.from_spec(st)
        fl = getattr(args, "flock", "")
        self.flock = FlockFilter.from_spec(fl)
        nm = getattr(args, "night_mover", "")
        self.night = NightMoverFilter.from_spec(nm)
        self.name = (f"melez ({self.ours.name} + YOLO11n {Path(args.weights).parent.parent.name}"
                     + (f", conf {args.yolo_conf}" if getattr(args, "yolo_conf", 0.25) != 0.25 else "")
                     + (f", giriş {args.yolo_imgsz} px" if getattr(args, "yolo_imgsz", 640) != 640 else "")
                     + (f", koşula göre YOLO {cs}" if cs else "")
                     + (f", kuş bastırma {bm}" if bm is not None else "")
                     + (f", en büyük kutu alanı {args.max_area}" if getattr(args, "max_area", None) is not None else "")
                     + (f", ikinci YOLO {y2}" if y2 else "")
                     + (f", yalnız bizim tespitte olasılık ≥ {args.ours_only_min}" if args.ours_only_min else "")
                     + (f", sabit nesne süzgeci {st}" if st else "")
                     + (f", sürü kuralı {fl}" if fl else "")
                     + (f", gece hareketli {nm}" if nm else "")
                     + (f", düşük güven kapısı {gt}" if gt else "")
                     + (f", ikinci bakış {sl}" if sl else "") + ")")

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

    def condition(self):
        return self.ours.condition()

    def __call__(self, frame):
        from drone.hybrid import fuse, ours_only_threshold
        dets, cands = self.ours(frame)
        moving = self.ours.det.gen.cam_moving
        oom = ours_only_threshold(self.ours_only_min, moving)
        gen = self.ours.det.gen
        fused = fuse(dets, self.yolo(frame, gen.condition if gen.vis is not None else None), oom)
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
        return [(b, sc) for b, sc, _ in fused], cands


class Yolo:
    def __init__(self, args):
        from ultralytics import YOLO
        self.model, self.device = YOLO(args.weights), args.device
        self.imgsz, self.conf = args.yolo_imgsz, args.yolo_conf
        self.name = f"YOLO11n ({Path(args.weights).parent.parent.name}, giriş {self.imgsz} px, conf {self.conf})"

    def reset(self):
        pass

    def __call__(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = [((int(x1), int(y1), int(x2 - x1), int(y2 - y1)), float(s))
               for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                                 r.boxes.conf.cpu().numpy()) if int(c) == 0]
        return out, None


def make_sim(kind, sev, seed):
    if kind == "temiz":
        return None
    if kind in KINDS:
        return WeatherSim(kind, sev, seed=seed)
    if kind in GLASS_KINDS:  # cam arkasından çekim: toz, damla, buğu, yansıma
        return GlassSim(kind, sev, seed=seed)
    return CameraSim(kind, sev, seed=seed)


def sim_keep(sim, i):
    return sim.keep(i) if hasattr(sim, "keep") else True


TEMPORAL = (3, 5)  # (k, n); main() --temporal ile değiştirir


def run_condition(system, frames_by_video, kind, sev, seed):
    """frames_by_video: {video: [(kare yolu, gts, etiketler)]}"""
    m = {"n": 0, "cand": 0, "hit": 0, "fp": 0, "frames": 0,
         "sade_n": 0, "sade_hit": 0, "karmasik_n": 0, "karmasik_hit": 0}
    for vi, (video, items) in enumerate(frames_by_video.items()):
        system.reset()
        tf = TemporalFilter(TEMPORAL[1], TEMPORAL[0])
        sim = make_sim(kind, sev, seed + vi)
        for i, (path, gts, tags) in enumerate(items):
            if sim is not None and not sim_keep(sim, i):  # düşük kare hızı: atlanan kare hiç görülmez
                continue
            frame = cv2.imread(str(path))
            img = sim(frame) if sim else frame
            dets, cands = system(img)
            s = frame.shape[1] / img.shape[1]
            if s != 1:  # düşük çözünürlüklü kamera: kare küçük işlendi, kutular ilk boyuta ölçeklenir
                up = lambda bx: tuple(int(round(v * s)) for v in bx)  # noqa: E731
                dets = [(up(bx), sc) for bx, sc in dets]
                cands = None if cands is None else [up(bx) for bx in cands]
            m["kosul_" + getattr(system, "condition", lambda: "normal")()] = m.get("kosul_" + getattr(system, "condition", lambda: "normal")(), 0) + 1
            conf = tf(dets)
            boxes = [b for b, _ in conf]
            m["frames"] += 1
            for g, tag in zip(gts, tags):
                hit = is_hit(g, boxes)
                m["n"] += 1
                m["hit"] += hit
                m["cand"] += bool(cands is not None and is_hit(g, cands))
                key = "sade" if tag == "sade" else "karmasik"
                m[f"{key}_n"] += 1
                m[f"{key}_hit"] += hit
            m["fp"] += sum(1 for b in boxes if not is_hit(b, gts))
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["ours", "yolo", "hybrid"], default="ours")
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--set", action="append", help="aday ayarı üzerine yaz: bolum.anahtar=deger")
    ap.add_argument("--ours-only-min", type=float, default=None,
                    help="melez: yalnız bizim sistemin bulduğu tespitler için en düşük CNN olasılığı")
    ap.add_argument("--night-threshold", type=float, default=None, help="gece algılanınca CNN eşiği")
    ap.add_argument("--enhance", default="", help="auto | gece | sis | yagis | off (boş = ayar dosyasındaki gibi)")
    ap.add_argument("--motion-min", type=float, default=0.75)
    ap.add_argument("--flock", default="", help="melez: sürü kuralı, ör. det:4 ya da aday:5/5 (boş = kapalı)")
    ap.add_argument("--night-mover", default="", help="melez: gece yer değiştiren zayıf tespitler, ör. 25/5 (boş = kapalı)")
    ap.add_argument("--gate", default="", help="melez: düşük güven kapısı (src/drone/hybrid.py:LowConfGate), ör. iz:10+bizim:0.05")
    ap.add_argument("--second-look", default="", help="melez: izlenen hedef kaybolunca yakından ikinci bakış, kırpıntı:güven[:kare[:ardışık]], ör. 320:0.5 (boş = kapalı)")
    ap.add_argument("--static-filter", default="", help="melez: sabit nesne süzgeci pencere/en az görülme, ör. 25/5")
    ap.add_argument("--temporal", default="3/5", help="zamansal doğrulama k/n (n karenin k tanesinde görülmeli; 1/1 = kapalı)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_hava_kus" / "weights" / "best.pt"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--yolo-conf", type=float, default=0.25, help="YOLO11n güven eşiği (yolo ve melez)")
    ap.add_argument("--yolo-imgsz", type=int, default=640, help="YOLO11n giriş boyutu (yolo ve melez; piksel, uzun kenar)")
    ap.add_argument("--bird-margin", type=float, default=None,
                    help="melez: aynı nesnede kuş güveni ≥ drone güveni - pay ise drone kutusunu at (boş = kapalı)")
    ap.add_argument("--yolo-cond", default="", help="melez: koşula göre YOLO ağırlığı, ör. yagis=yol,sis=yol (boş = kapalı)")
    ap.add_argument("--yolo2", default="", help="melez: ikinci YOLO, ağırlık:giriş:güven (boş = yok)")
    ap.add_argument("--max-area", type=float, default=None,
                    help="melez: kare alanına oranı bunu aşan YOLO drone kutularını at, ör. 0.2 (boş = kapalı)")
    ap.add_argument("--videos", default="video03,video05,video13,video16,video19,video20")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--kinds", default="temiz," + ",".join(KINDS))
    ap.add_argument("--severities", default="1,2,3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    global TEMPORAL
    TEMPORAL = tuple(int(v) for v in args.temporal.split("/"))
    cv2.setNumThreads(args.threads)

    frames = {}
    for v in args.videos.split(","):
        items = []
        for i, (p, gts) in enumerate(dut_tracking(v)):
            if i >= args.max_frames:
                break
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            items.append((p, gts, [background_tag(background_clutter(gray, g)) for g in gts]))
        frames[v] = items
    print(f"{sum(len(x) for x in frames.values())} kare", flush=True)

    system = {"ours": Ours, "yolo": Yolo, "hybrid": Hybrid}[args.system](args)
    results = []
    kinds = []
    for k in args.kinds.split(","):
        kinds += ["temiz", *CAM_KINDS, *CAM_PROFILES] if k == "kamera" else [k]
    for kind in kinds:
        for sev in ([0] if kind == "temiz" or kind in CAM_PROFILES else [int(s) for s in args.severities.split(",")]):
            t0 = time.time()
            m = run_condition(system, frames, kind, sev, args.seed)
            row = {"kosul": kind, "siddet": sev, "kare": m["frames"], "drone": m["n"],
                   "aday_yakalama": m["cand"] / m["n"] if args.system != "yolo" else None,
                   "duyarlilik": m["hit"] / m["n"],
                   "sade": m["sade_hit"] / m["sade_n"] if m["sade_n"] else None,
                   "karmasik": m["karmasik_hit"] / m["karmasik_n"] if m["karmasik_n"] else None,
                   "sade_n": m["sade_n"], "karmasik_n": m["karmasik_n"],
                   "yanlis_alarm_kare": m["fp"] / m["frames"], "sure_sn": round(time.time() - t0, 1),
                   "gorus": {k[6:]: v for k, v in m.items() if k.startswith("kosul_")}}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}.json").write_text(json.dumps({"sistem": system.name, "videolar": args.videos,
                                                      "kare_video": args.max_frames, "sonuc": results},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    lines = [f"# Dayanıklılık testi: {system.name}", "",
             f"Videolar: {args.videos} (her biri ilk {args.max_frames} kare); hareket koşulu + zamansal {args.temporal}.", "",
             "| Koşul | Şiddet | Aday yakalama | Duyarlılık | Sade | Karmaşık | Yanlış alarm / kare |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['kosul']} | {r['siddet'] or '-'} | {f(r['aday_yakalama'])} | {f(r['duyarlilik'])} | "
                     f"{f(r['sade'])} | {f(r['karmasik'])} | {r['yanlis_alarm_kare']:.3f} |")
    (OUT / f"{args.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
