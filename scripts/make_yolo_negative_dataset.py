"""YOLO11n için zor negatif veri seti: drone olmayan videolardan etiketsiz arka plan görüntüleri.

CNN'imize verilen oda negatiflerinin (scripts/make_negative_crops.py) aynısı YOLO11n'ye de verilir; karşılaştırma adil
kalsın. Ultralytics etiket dosyası olmayan görüntüyü arka plan görüntüsü sayar (hiçbir kutu yok). Görüntüler
data/yolo_negatif/images/{train,val} altına yazılır; data/yolo_hava_negatif.yaml kötü hava veri setiyle birleştirir.
Test bölümü değişmez (yanlış alarm ayrı test kaydında ölçülür).

Örnek:
  python scripts/make_yolo_negative_dataset.py --train data/raw/negatif/oda_1.mp4 --val data/raw/negatif/oda_2.mp4
  yolo detect train data=data/yolo_hava_negatif.yaml model=runs/yolo/yolo11n_hava/weights/best.pt epochs=15 \\
       batch=32 optimizer=SGD lr0=0.003 warmup_epochs=1 close_mosaic=5 project=<proje>/runs/yolo name=yolo11n_hava_negatif
"""
import argparse
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "yolo_negatif"
BASE = ROOT / "data" / "yolo_hava"


def dump(video, split, step):
    cap = cv2.VideoCapture(str(video))
    stem, i, n = Path(video).stem, 0, 0
    d = OUT / "images" / split
    d.mkdir(parents=True, exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(d / f"neg_{stem}_{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
        i += 1
    cap.release()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {"train": 0, "val": 0}
    for v in args.train:
        counts["train"] += dump(v, "train", args.step)
    for v in args.val:
        counts["val"] += dump(v, "val", args.step)
    yaml_path = ROOT / "data" / "yolo_hava_negatif.yaml"
    yaml_path.write_text(
        f"# kötü hava YOLO veri seti + drone olmayan arka plan görüntüleri (scripts/make_yolo_negative_dataset.py)\n"
        f"train:\n  - {(BASE / 'images' / 'train').as_posix()}\n  - {(OUT / 'images' / 'train').as_posix()}\n"
        f"val:\n  - {(BASE / 'images' / 'val').as_posix()}\n"
        + (f"  - {(OUT / 'images' / 'val').as_posix()}\n" if counts["val"] else "")
        + f"test: {(BASE / 'images' / 'test').as_posix()}\n"
        "names:\n  0: drone\n  1: bird\n", encoding="utf-8")
    n_base = len(list((BASE / "images" / "train").glob("*")))
    print(f"arka plan görüntüsü: eğitim {counts['train']} (kötü hava setinin %{100 * counts['train'] / n_base:.1f}'i), "
          f"doğrulama {counts['val']}; {yaml_path}")


if __name__ == "__main__":
    main()
