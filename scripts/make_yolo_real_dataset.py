"""Gerçek gece / yağmur / hava aracı verisinden YOLO eğitim seti (sınıflar: 0 drone, 1 bird).

Kaynaklar (data/raw altında; indirme ve seçim: README "Ek veri setleri"):
  - Anti-UAV300 (RGB yarısı, MIT): yerdeki kameradan gündüz ve gece drone videoları, 1920x1080.
    Kendi train / val / test bölümü aynen kullanılır; test bölümü eğitime hiç girmez (gerçek gece testi).
    Gece videolarından daha sık kare alınır (eksik olduğumuz koşul).
  - FRED (RGB kareleri, Apache-2.0): tripod üstünde sabit kamera; seçilen gece / yağmur dizileri
    (scripts/fred_fetch.py). Kanonik train dizileri eğitim+doğrulama, kanonik test dizileri gerçek test.
  - Halmstad (görünür ışık, serbest kullanım): uçak ve helikopter videoları boş etiketli "drone yok" örneği.
    Etiketleri okunamayan MATLAB biçiminde olduğundan drone ve kuş videoları kullanılmaz.

Görüntüler en fazla 1280 px genişliğe küçültülüp JPEG yazılır (eğitim 640'ta).
Çıktı: data/yolo_gercek/{images,labels}/{train,val,test_antiuav,test_fred}
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "yolo_gercek"
MAXW = 1280


def write(split, name, img, boxes):
    """boxes: [(cls, x, y, w, h)] piksel, sol üst köşe."""
    h0, w0 = img.shape[:2]
    s = min(1.0, MAXW / w0)
    if s < 1:
        img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = []
    for c, x, y, w, h in boxes:
        x1, y1, x2, y2 = max(0, x), max(0, y), min(w0, x + w), min(h0, y + h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / w0:.6f} {(y1 + y2) / 2 / h0:.6f} {(x2 - x1) / w0:.6f} {(y2 - y1) / h0:.6f}")
    (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def antiuav(step_day, step_night):
    n = {}
    for split_src, split in (("train", "train"), ("val", "val"), ("test", "test_antiuav")):
        vids = sorted((RAW / "antiuav" / split_src).glob("*/visible.mp4"))
        for v in tqdm(vids, desc=f"antiuav {split_src}"):
            j = json.loads(v.with_suffix(".json").read_text())
            cap = cv2.VideoCapture(str(v))
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, nf // 2)
            ok, mid = cap.read()
            night = ok and mid.mean() < 40
            step = step_night if night else step_day
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            i = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                if i % step == step // 2 and i < len(j["exist"]):
                    b = j["gt_rect"][i]
                    boxes = [(0, *map(int, b))] if j["exist"][i] and len(b) == 4 and b[2] > 0 else []
                    write(split, f"au_{'gece' if night else 'gunduz'}_{v.parent.name}_{i:05d}", f, boxes)
                    n[split] = n.get(split, 0) + 1
                i += 1
    return n


def _fred_time(stem):
    """Video_<seq>_HH_MM_SS.micro -> saniye (günün saati)."""
    m = re.search(r"_(\d+)_(\d+)_(\d+)\.(\d+)$", stem)
    if not m:
        return None
    h, mi, se, us = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(se) + float("0." + us)


def fred(test_seqs):
    """data/raw/fred/<split>/<seq>/<seq>/RGB/*.jpg; coordinates_rgb.txt zamanları ilk kareye göre saniye."""
    n = {}
    sel = json.loads((RAW / "fred" / "secim.json").read_text())
    for rec in tqdm(sel, desc="fred"):
        d = RAW / "fred" / rec["split"] / rec["seq"] / rec["seq"]
        frames = sorted((d / "RGB").glob("*.jpg"))
        ann = {}
        for line in (d / "coordinates_rgb.txt").read_text().splitlines():
            if ":" not in line:
                continue
            t, rest = line.split(":", 1)
            p = [s.strip() for s in rest.split(",")]
            x1, y1, x2, y2 = map(float, p[:4])
            ann.setdefault(float(t), []).append((0, int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
        times = np.array(sorted(ann))
        t0 = _fred_time(frames[0].stem)  # fred_fetch ilk kareyi her zaman indirir (names[::step])
        split = "test_fred" if rec["seq"] in test_seqs else ("val" if int(rec["seq"]) % 5 == 0 else "train")
        for fp in frames:
            t = _fred_time(fp.stem)
            if t is None:
                continue
            t -= t0
            boxes = []
            if len(times):
                k = np.abs(times - t).argmin()
                if abs(times[k] - t) <= 0.017:
                    boxes = ann[times[k]]
            write(split, f"fred_{rec['kosul']}_{rec['seq']}_{fp.stem}", cv2.imread(str(fp)), boxes)
            n[split] = n.get(split, 0) + 1
    return n


def halmstad(per_video, seed):
    n = {}
    vids = sorted((RAW / "halmstad").glob("*/Data/Video_V/V_*.mp4"))
    vids = [v for v in vids if "_AIRPLANE_" in v.name or "_HELICOPTER_" in v.name]
    rng = random.Random(seed)
    for v in tqdm(vids, desc="halmstad"):
        split = "val" if rng.random() < 0.2 else "train"
        cap = cv2.VideoCapture(str(v))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for k in range(per_video):
            cap.set(cv2.CAP_PROP_POS_FRAMES, nf * (2 * k + 1) // (2 * per_video))
            ok, f = cap.read()
            if ok:
                write(split, f"halm_{v.stem}_{k}", f, [])
                n[split] = n.get(split, 0) + 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=["antiuav", "fred", "halmstad"])
    p.add_argument("--au-step-day", type=int, default=30)
    p.add_argument("--au-step-night", type=int, default=15)
    p.add_argument("--halm-per-video", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if "antiuav" in a.only:
        print("antiuav", antiuav(a.au_step_day, a.au_step_night))
    if "fred" in a.only:
        test = set(s.strip("/") for s in (RAW / "fred" / "test_split.txt").read_text().split())
        print("fred", fred(test))
    if "halmstad" in a.only:
        print("halmstad", halmstad(a.halm_per_video, a.seed))


if __name__ == "__main__":
    sys.exit(main())
