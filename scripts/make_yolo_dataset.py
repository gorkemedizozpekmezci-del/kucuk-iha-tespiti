"""YOLO karşılaştırması için veri seti (H4). CNN ile aynı kaynaklar ve aynı bölümler kullanılır.

Sınıflar: 0 = drone, 1 = bird
  - DUT tespit: train/val/test aynen (yalnız drone)
  - FBD-SV-2024: bölüm, kırpıntı manifest'indeki video bölümünden alınır; her 3. kare (kuşsuz kareler de dahil)
  - Mendeley: bölüm, manifest'teki benzerlik grubu bölümünden alınır

Görüntüler kopyalanmaz, sabit bağlantı (hardlink) ile eklenir; FBD kareleri videodan çıkarılıp JPEG yazılır.

Çıktı: data/yolo/{images,labels}/{train,val,test}, data/yolo/data.yaml
"""
import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drone.datasets import FBD_DIR, dut_detection, fbd_frames  # noqa: E402
from make_mendeley_crops import MEND_DIR, read_yolo  # noqa: E402

OUT = ROOT / "data" / "yolo"
STEP = 3


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_labels(path, boxes, W, H):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for cls, (x, y, w, h) in boxes:
            f.write(f"{cls} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    with open(ROOT / "data" / "crops" / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fbd_split = {}   # video -> (fbd bölümü, bizim bölüm)
    mend_split = {}  # mendeley ad -> bizim bölüm
    for r in rows:
        if r["source"] == "fbd":
            video = r["image"].rsplit("_", 1)[0]
            fbd_split[video] = r["split"]
        elif r["source"] == "mendeley":
            mend_split[r["image"].split("|")[0]] = r["split"]

    counts = {}

    def add(split, kind):
        counts[(split, kind)] = counts.get((split, kind), 0) + 1

    # DUT
    for split in ("train", "val", "test"):
        for img, gts in tqdm(list(dut_detection(split)), desc=f"dut {split}"):
            im = cv2.imread(str(img))
            H, W = im.shape[:2]
            name = f"dut_{split}_{img.stem}"
            link(img, OUT / "images" / split / f"{name}.jpg")
            write_labels(OUT / "labels" / split / f"{name}.txt", [(0, b) for b in gts], W, H)
            add(split, "dut")

    # FBD
    for video, split in tqdm(sorted(fbd_split.items()), desc="fbd"):
        fbd_sub = "val" if split == "test" else "train"
        for idx, frame, birds in fbd_frames(video, fbd_sub, step=STEP):
            H, W = frame.shape[:2]
            name = f"fbd_{video}_{idx:06d}"
            p = OUT / "images" / split / f"{name}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_labels(OUT / "labels" / split / f"{name}.txt", [(1, b) for b in birds], W, H)
            add(split, "fbd")

    # Mendeley
    for sub in ("valid", "test"):
        for img in sorted((MEND_DIR / sub / "images").glob("*.jpg")):
            name = f"mend_{sub}_{img.stem.replace(' ', '').replace('(', '_').replace(')', '')}"
            split = mend_split.get(name)
            cls = {"D": 0, "B": 1}.get(img.stem[:1])
            if split is None or cls is None:
                continue
            gts = read_yolo(MEND_DIR / sub / "labels" / (img.stem + ".txt"), 640, 640)
            link(img, OUT / "images" / split / f"{name}.jpg")
            write_labels(OUT / "labels" / split / f"{name}.txt", [(cls, b) for b in gts], 640, 640)
            add(split, "mendeley")

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: drone\n  1: bird\n", encoding="utf-8")
    for k in sorted(counts):
        print(k, counts[k])


if __name__ == "__main__":
    main()
