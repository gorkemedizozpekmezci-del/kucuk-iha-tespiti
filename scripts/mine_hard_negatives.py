"""Etiketli eğitim görüntülerinden zor negatif madenciliği: CNN'in drone sandığı ama hiçbir drone etiketine
denk gelmeyen adaylar (yanlış alarmlar) kırpıntı olarak manifest.csv'ye eklenir.

Neden: melez sistemin yanlış alarmının neredeyse tamamı bizim CNN'in tek başına verdiği tespitlerden gelir
(DUT görüntü başına 0,24, YOLO11n 0,04). Mevcut arka plan kırpıntıları her görüntüden rastgele seçilmiş
adaylardır; çoğu kolaydır. Burada tam tespit hattı (aday üretimi + CNN) eğitim görüntülerinde çalıştırılır ve
CNN'in drone olasılığı `--hard-thr` üstünde olup hiçbir drone kutusuyla eşleşmeyen adaylar alınır:
  - bir kuş etiketiyle eşleşiyorsa etiket "bird" (Mendeley kuş görüntüleri, FBD-SV kuş videoları),
  - değilse "background".

`--pos-thr` verilirse kaçırılan drone'lar da toplanır (zor pozitif): bir drone etiketiyle eşleşen adaylar
varken en yüksek drone olasılığı bu eşiğin altındaysa o aday "drone" etiketiyle eklenir. Böylece yanlış alarm
eğitimi drone'ları fazla temkinli tanımaya itmez.

`--weather yagmur,gece` verilirse kareler önce yapay havadan geçirilir (src/drone/weather.py): her video ya da
bağımsız görüntü için tür sırayla, şiddet `--weather-sev` içinden rastgele seçilir; kırpıntılar bozulmuş kareden
alınır. `--trk-passes 2` her takip videosunu iki kez (ör. bir yağmurlu, bir gece) işler.

Yalnız eğitim / doğrulama bölümleri kullanılır; test görüntüleri hiç işlenmez (DUT kendi bölümü, Mendeley
manifest'teki grup bölümü, FBD-SV train / val klasörü, DUT takip videolarından hiçbir testte kullanılmayanlar:
`--trk-videos`). Kaynak adları: dut_<ek>, mend_<ek>, fbd_<ek>, trk_<ek> (`--suffix`, varsayılan zor);
yeniden çalıştırmak yalnız bu kaynakların eski kayıtlarını siler.

Örnek:
  python scripts/mine_hard_negatives.py --run models/cnn3mb_negatif --sets dut mendeley fbd
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drone.crops import crop_patch  # noqa: E402
from drone.datasets import dut_detection, dut_tracking, fbd_frames, fbd_videos  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.evaluate import is_hit, size_bin  # noqa: E402
from drone.weather import WeatherSim  # noqa: E402
from make_mendeley_crops import MEND_DIR, read_yolo  # noqa: E402

FIELDS = ["path", "split", "label", "source", "image", "x", "y", "w", "h", "size_bin", "background"]
CROPS = ROOT / "data" / "crops"


def dut_items(split, step):
    for k, (img, gts) in enumerate(dut_detection(split)):
        if k % step == 0:
            yield f"{split}_{img.stem}", split, cv2.imread(str(img)), gts, [], True, True


def mendeley_items(step):
    with open(CROPS / "manifest.csv", newline="", encoding="utf-8") as f:
        split_of = {r["image"].split("|")[0]: r["split"] for r in csv.DictReader(f) if r["source"] == "mendeley"}
    k = 0
    for sub in ("train", "valid", "test"):
        for img in sorted((MEND_DIR / sub / "images").glob("*.jpg")):
            name = f"mend_{sub}_{img.stem.replace(' ', '').replace('(', '_').replace(')', '')}"
            split = split_of.get(name)
            if split not in ("train", "val"):
                continue  # test grubu ya da manifest'te olmayan görüntü
            k += 1
            if k % step:
                continue
            boxes = read_yolo(MEND_DIR / sub / "labels" / (img.stem + ".txt"), 640, 640)
            frame = cv2.imread(str(img))
            drones, birds = (boxes, []) if img.stem.startswith("D") else ([], boxes)
            yield name, split, frame, drones, birds, True, True


def fbd_items(step, max_videos):
    """Yalnız FBD-SV train klasörü; bölüm (train / val) kırpıntı manifest'indeki video bölümünden alınır.
    FBD-SV'nin val klasörü bizim test setimizdir (scripts/make_yolo_dataset.py, eval_e2e.py --sets fbd): oradan
    madencilik yapılmaz. (Önceki sürüm val klasörünü doğrulama bölümüne koyuyordu; fbd_zor / fbd_zor2 kaynaklarındaki
    o 47 kırpıntı manifest'te "test_sizinti" bölümüne alındı, eğitimde kullanılmaz.)"""
    with open(CROPS / "manifest.csv", newline="", encoding="utf-8") as f:
        split_of = {r["image"].rsplit("_", 1)[0]: r["split"] for r in csv.DictReader(f) if r["source"] == "fbd"}
    vids = [v for v in fbd_videos("train") if split_of.get(v) in ("train", "val")]
    if max_videos:
        vids = vids[:: max(1, len(vids) // max_videos)][:max_videos]
    for v in vids:
        for i, frame, birds in fbd_frames(v, "train", step=step):
            yield f"{v}_{i:05d}", split_of[v], frame, [], birds, True, True


def trk_items(videos, val_videos, step, passes=1):
    """Takip videoları sırayla işlenir (kare farkı adayları gerçek kullanımdaki gibi); her `step` karede bir alınır."""
    for k in range(passes):
        for v in videos:
            split = "val" if v in val_videos else "train"
            tag = f"{v}_p{k}" if passes > 1 else v
            for i, (f, gts) in enumerate(dut_tracking(v)):
                yield f"{tag}_{i:05d}", split, cv2.imread(str(f)), gts, [], i % step == 0, i == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "tum_hava.yaml"))
    ap.add_argument("--sets", nargs="+", default=["dut", "mendeley", "fbd"])
    ap.add_argument("--hard-thr", type=float, default=0.5)
    ap.add_argument("--per-image", type=int, default=3)
    ap.add_argument("--dut-step", type=int, default=1)
    ap.add_argument("--mend-step", type=int, default=1)
    ap.add_argument("--fbd-step", type=int, default=10)
    ap.add_argument("--fbd-videos", type=int, default=0, help="her bölümden en çok bu kadar video (0 = hepsi)")
    ap.add_argument("--pos-thr", type=float, default=0.0, help="kaçırılan drone eşiği (0 = zor pozitif toplama)")
    ap.add_argument("--trk-videos", default="video09,video10,video11,video12,video14,video15,video17,video18",
                    help="hiçbir testte kullanılmayan DUT takip videoları")
    ap.add_argument("--trk-val", default="video18", help="bunlar doğrulama bölümüne")
    ap.add_argument("--trk-step", type=int, default=5)
    ap.add_argument("--suffix", default="zor", help="kaynak adı eki: dut_<ek>, mend_<ek> ...")
    ap.add_argument("--trk-passes", type=int, default=1, help="her takip videosu kaç kez işlensin (yapay havayla)")
    ap.add_argument("--weather", default="", help="yapay hava türleri, ör. yagmur,gece (boş = yok)")
    ap.add_argument("--weather-sev", default="1,2,3")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ccfg = cfg["crop"]
    det = Detector(cfg, args.run, "opencv", "cpu", 4, 0.5, 0.5, None)
    sources = {k: f"{v}_{args.suffix}" for k, v in (("dut", "dut"), ("mendeley", "mend"), ("fbd", "fbd"), ("trk", "trk"))}
    mine_src = {sources[s] for s in args.sets}

    manifest = CROPS / "manifest.csv"
    backup = CROPS / "manifest_zorsuz.csv"
    if not backup.exists():
        shutil.copy(manifest, backup)
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] not in mine_src]
    for src in mine_src:
        for old in CROPS.glob(f"*/*/{src}_*.png"):
            old.unlink()

    for s in args.sets:
        src = sources[s]
        if s == "dut":
            items = (it for sp in ("train", "val") for it in dut_items(sp, args.dut_step))
        elif s == "mendeley":
            items = mendeley_items(args.mend_step)
        elif s == "trk":
            items = trk_items(args.trk_videos.split(","), args.trk_val.split(","), args.trk_step, args.trk_passes)
        else:
            items = fbd_items(args.fbd_step, args.fbd_videos)
        stats = {"görüntü": 0, "background": 0, "bird": 0, "drone": 0}
        kinds = [k for k in args.weather.split(",") if k]
        sevs = [int(v) for v in args.weather_sev.split(",")]
        rng, n_reset, sim = np.random.default_rng(args.seed), 0, None
        for name, split, frame, drones, birds, take, reset in tqdm(items, desc=src):
            if frame is None:
                continue
            if reset:
                det.gen.reset()  # bağımsız görüntü ya da yeni video: önceki kareyle fark alınmasın
                if kinds:  # tür sırayla (dengeli), şiddet rastgele; video boyunca aynı benzetim
                    m = re.search(r"_p(\d+)_", name)  # takip videosunun kaçıncı geçişi: her geçişte başka tür
                    kind = kinds[(n_reset + (int(m.group(1)) if m else 0)) % len(kinds)]
                    sim = WeatherSim(kind, int(rng.choice(sevs)), seed=int(rng.integers(1 << 30)))
                    stats[kind] = stats.get(kind, 0) + 1
                    n_reset += 1
            if sim is not None:
                frame = sim(frame)
            _, probs, boxes = det(frame)
            if not take:
                continue
            stats["görüntü"] += 1
            p = [float(pr[det.drone_idx]) for pr in probs]
            hard = [j for j in sorted(range(len(boxes)), key=lambda j: -p[j])
                    if p[j] >= args.hard_thr and not any(is_hit(g, [boxes[j]]) for g in drones)][: args.per_image]
            pos = []
            if args.pos_thr > 0:
                for g in drones:
                    match = [j for j in range(len(boxes)) if is_hit(g, [boxes[j]])]
                    if match:
                        j = max(match, key=lambda j: p[j])
                        if p[j] < args.pos_thr and j not in pos:
                            pos.append(j)
            for j in hard + pos:
                b = tuple(int(v) for v in boxes[j])
                if b[2] <= 0 or b[3] <= 0:
                    continue
                if j in pos:
                    label = "drone"
                else:
                    label = "bird" if any(is_hit(g, [b]) for g in birds) else "background"
                patch, _ = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                rel = Path(split) / label / f"{src}_{name}_{j}.png"
                (CROPS / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(CROPS / rel), patch)
                rows.append(dict(path=rel.as_posix(), split=split, label=label, source=src, image=name,
                                 x=b[0], y=b[1], w=b[2], h=b[3], size_bin=size_bin(b), background=""))
                stats[label] += 1
        print(src, stats, flush=True)

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"manifest: {len(rows)} satır")


if __name__ == "__main__":
    main()
