"""Anti-UAV RGB videolarına gömülü nişangâh köşelerini (ince, uzun, düz yatay/dikey çizgiler) siler.

Çizgiler drone'un çevresinde durduğu için YOLO "köşelerin ortası drone" kısayolunu öğrenebilir.
İnce çizgi pikselleri: |görüntü - 5x5 medyan| yüksek ve 1x31 / 31x1 açma işleminden sağ çıkan pikseller.
Drone kutusunun içi (biraz genişletilmiş) maskelenmez. Maske, çevreden doldurma (inpaint) ile silinir.
Kullanım: python scripts/antiuav_remove_overlay.py data/yolo_gercek [--limit N --preview out.jpg]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def line_mask(img, boxes, length=31, thr=40):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    d = cv2.absdiff(g, cv2.medianBlur(g, 5))
    m = (d > thr).astype(np.uint8)
    hor = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    ver = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    mask = cv2.dilate(hor | ver, np.ones((3, 3), np.uint8))
    h, w = g.shape
    for x, y, bw, bh in boxes:
        pad = 0.15
        x1, y1 = int((x - bw / 2 - pad * bw) * w), int((y - bh / 2 - pad * bh) * h)
        x2, y2 = int((x + bw / 2 + pad * bw) * w) + 1, int((y + bh / 2 + pad * bh) * h) + 1
        mask[max(0, y1):y2, max(0, x1):x2] = 0
    return mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--preview", default="")
    a = p.parse_args()
    files = sorted(Path(a.root).glob("images/*/au_*.jpg"))
    if a.limit:
        files = files[::max(1, len(files) // a.limit)][:a.limit]
    tiles, frac = [], []
    for f in files:
        img = cv2.imread(str(f))
        lab = Path(str(f).replace("images", "labels")).with_suffix(".txt")
        boxes = [tuple(map(float, l.split()[1:])) for l in lab.read_text().splitlines() if l.strip()]
        mask = line_mask(img, boxes)
        frac.append(mask.mean())
        out = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA) if mask.any() else img
        if a.preview:
            tiles.append(cv2.resize(np.hstack([img, out]), (960, 270)))
        else:
            cv2.imwrite(str(f), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{len(files)} görüntü, maskelenen piksel oranı ort. {np.mean(frac):.4f}, en çok {np.max(frac):.4f}")
    if a.preview:
        cv2.imwrite(a.preview, np.vstack(tiles))


if __name__ == "__main__":
    sys.exit(main())
