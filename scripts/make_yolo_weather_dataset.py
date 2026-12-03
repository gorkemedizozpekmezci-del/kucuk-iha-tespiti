"""YOLO11n için kötü hava eğitim seti: data/yolo'nun eğitim görüntülerinin bir kısmına yapay hava eklenir.

Bizim CNN'in tüm hava ince ayarıyla (configs/cnn_weather_ft.yaml, %30 artırma) karşılaştırılabilir olsun diye:
  - eğitim görüntülerinin %30'una rastgele hava (sis / gece / yağmur / kar, şiddet 1-3; src/drone/weather.py) eklenir,
    kalanı ve etiketler aynen (sabit bağlantı) alınır
  - doğrulama ve test bölümü dokunulmadan, temiz kalır (seçim temiz doğrulamaya göre yapılır, CNN'de olduğu gibi)
Fark: CNN her epoch'ta kırpıntıya yeni rastgele hava görür; burada her görüntünün tek, sabit bir havalı kopyası var.

Örnek:
  python scripts/make_yolo_weather_dataset.py
  yolo detect train data=data/yolo_hava/data.yaml model=runs/yolo/yolo11n/weights/best.pt epochs=15 lr0=0.002 ...
Çıktı: data/yolo_hava/{images,labels}/{train,val,test}, data/yolo_hava/data.yaml
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.weather import apply_random  # noqa: E402

SRC, OUT = ROOT / "data" / "yolo", ROOT / "data" / "yolo_hava"


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=float, default=0.3, help="yapay hava eklenecek eğitim görüntüsü oranı")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    n_weather = 0
    for split in ("train", "val", "test"):
        imgs = sorted((SRC / "images" / split).glob("*.jpg"))
        for img in tqdm(imgs, desc=split):
            lab = SRC / "labels" / split / (img.stem + ".txt")
            if lab.exists():
                link(lab, OUT / "labels" / split / lab.name)
            dst = OUT / "images" / split / img.name
            if split == "train" and rng.random() < args.p:
                im = cv2.imread(str(img))
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst.unlink()  # sabit bağlantıysa kaynağı değiştirmemek için önce bağlantıyı kaldır
                cv2.imwrite(str(dst), apply_random(im, rng, p=1.0), [cv2.IMWRITE_JPEG_QUALITY, 95])
                n_weather += 1
            else:
                link(img, dst)
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: drone\n  1: bird\n", encoding="utf-8")
    print(f"yapay hava eklenen eğitim görüntüsü: {n_weather}")


if __name__ == "__main__":
    main()
