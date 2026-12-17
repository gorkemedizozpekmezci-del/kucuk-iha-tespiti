"""Anti-UAV RGB test videolarından uçtan uca (sıralı kare) değerlendirme kümesi hazırlar.

Her test videosunun ilk N ardışık karesi 1280 genişliğe küçültülür, gömülü nişangâh çizgileri
YOLO verisindeki gibi silinir (antiuav_remove_overlay.line_mask) ve
data/e2e_antiuav/<gece|gunduz>_<video>/NNNNN.jpg olarak yazılır; etiketler aynı klasörde
labels.json (kare başına [x1, y1, x2, y2] listesi, drone yoksa boş).
Kullanım: python scripts/make_antiuav_e2e.py [--frames 120] [--split val]  (val -> data/e2e_antiuav_val, ayar için)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from antiuav_remove_overlay import line_mask  # noqa: E402

WIDTH = 1280


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--split", default="test", choices=["test", "val"])
    a = p.parse_args()
    RAW = ROOT / "data" / "raw" / "antiuav" / a.split
    OUT = ROOT / "data" / ("e2e_antiuav" if a.split == "test" else "e2e_antiuav_val")
    for v in tqdm(sorted(RAW.glob("*/visible.mp4"))):
        j = json.loads(v.with_suffix(".json").read_text())
        cap = cv2.VideoCapture(str(v))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, nf // 2)
        ok, mid = cap.read()
        night = ok and mid.mean() < 40
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        d = OUT / f"{'gece' if night else 'gunduz'}_{v.parent.name}"
        if (d / "labels.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        labels = []
        for i in range(min(a.frames, len(j["exist"]))):
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            s = WIDTH / w
            f = cv2.resize(f, (WIDTH, round(h * s)), interpolation=cv2.INTER_AREA)
            H, W = f.shape[:2]
            b = j["gt_rect"][i]
            boxes = []
            if j["exist"][i] and len(b) == 4 and b[2] > 0 and b[3] > 0:
                x, y, bw, bh = (float(t) * s for t in b)
                x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + bw), min(H, y + bh)
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    boxes.append([x1, y1, x2, y2])
            norm = [((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H) for x1, y1, x2, y2 in boxes]
            mask = line_mask(f, norm)
            if mask.any():
                f = cv2.inpaint(f, mask, 3, cv2.INPAINT_TELEA)
            cv2.imwrite(str(d / f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            labels.append(boxes)
        (d / "labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    main()
