"""YOLO11n için kuş zor negatifi: kuş videolarında YOLO'nun bulduğu her kutu "kuş" olarak etiketlenir (sözde etiket).

Kuş sürüsü videolarında (drone yok) YOLO11n karelerin %27–73'ünde drone alarmı veriyordu. Etiketsiz arka plan
görüntüsü vermek burada yanlış olur: kuş sınıfı olan bir modele kuşları "hiçbir şey" diye öğretir. Bunun yerine
YOLO'nun bu karelerde bulduğu kutular (drone ya da kuş, güven >= `--conf`) sınıf 1 (kuş) etiketiyle yazılır;
drone sandığı kuşlar böylece doğru sınıfla yeniden öğretilir. YOLO'nun hiç bulamadığı kuşlar etiketsiz kalır
(küçük bir gürültü kaynağı).

Bölümleme CNN kırpıntılarıyla aynıdır (scripts/make_negative_crops.py): her videonun son `--val-tail` kısmı
doğrulama, aradaki 50 kare atlanır. Test videoları buraya verilmez. data/yolo_hava_kus.yaml, kötü hava veri
setini, oda negatiflerini (data/yolo_negatif) ve bu kuş setini birleştirir.

Örnek:
  python scripts/make_yolo_bird_dataset.py --train data/raw/negatif_web/kus_suru_4044339.mp4 \\
         data/raw/negatif_web/kus_guvercin_4457022.mp4
  yolo detect train data=data/yolo_hava_kus.yaml model=runs/yolo/yolo11n_hava_negatif/weights/best.pt epochs=10 \\
       batch=32 optimizer=SGD lr0=0.002 warmup_epochs=1 close_mosaic=3 project=<proje>/runs/yolo name=yolo11n_hava_kus
"""
import argparse
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "yolo_kus"
BASE = ROOT / "data" / "yolo_hava"
NEG = ROOT / "data" / "yolo_negatif"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "arsiv" / "yolo11n_hava_negatif" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--val-tail", type=float, default=0.15)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {"train": [0, 0], "val": [0, 0]}  # [görüntü, kutu]
    for video in args.train:
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stem, i = Path(video).stem, -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            split = "train" if i < n * (1 - args.val_tail) - 50 else "val" if i >= n * (1 - args.val_tail) else None
            if split is None or i % args.step:
                continue
            r = model.predict(frame, imgsz=640, conf=args.conf, device=args.device, verbose=False)[0]
            H, W = frame.shape[:2]
            lines = [f"1 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                     for x1, y1, x2, y2 in r.boxes.xyxy.cpu().numpy()]
            name = f"kus_{stem}_{i:06d}"
            (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            counts[split][0] += 1
            counts[split][1] += len(lines)
        cap.release()

    def dirs(split):
        ds = [BASE / "images" / split, NEG / "images" / split, OUT / "images" / split]
        return "".join(f"  - {d.as_posix()}\n" for d in ds if d.exists())

    yaml_path = ROOT / "data" / "yolo_hava_kus.yaml"
    yaml_path.write_text(
        "# kötü hava YOLO veri seti + oda arka planları + kuş sözde etiketleri (scripts/make_yolo_bird_dataset.py)\n"
        f"train:\n{dirs('train')}val:\n{dirs('val')}test: {(BASE / 'images' / 'test').as_posix()}\n"
        "names:\n  0: drone\n  1: bird\n", encoding="utf-8")
    print(f"kuş görüntüsü: eğitim {counts['train'][0]} ({counts['train'][1]} kutu), "
          f"doğrulama {counts['val'][0]} ({counts['val'][1]} kutu); {yaml_path}")


if __name__ == "__main__":
    main()
