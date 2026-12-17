"""YOLO11n 1280 modeli için zor örnek ağırlıklandırması ve ağaç / dal arka planları.

1280 modelin (runs/yolo/yolo11n_gercek_1280) zayıf yönleri: gerçek gece (Anti-UAV gece) ve FRED'de duyarlılık düşüşü,
benzetimli gecede yanlış alarm ve dikey çekimde ağaç dallarına verilen dev "drone" kutuları (melezde --max-area 0.2
ile bastırılıyor, ama bu yakın çekim drone'ları da düşürüyor).

1. Zor örnekler: model eğitim görüntülerinin hepsinde (yalnız train bölümleri; doğrulama ve test hiç girmez) çalışma
   ayarıyla (1280 piksel, güven 0,35) çalıştırılır. Drone kaçırılan (FN) ya da drone etiketine denk gelmeyen drone kutusu
   olan (FP) görüntüler bir liste dosyasına `--repeat` kez yazılır; eğitimde bu görüntüler fazladan görülür. Yeni
   görüntü eklenmez, yalnız modelin zorlandığı görüntülerin ağırlığı artar.
2. Ağaç / dal arka planları (boş etiket): data/raw/negatif_web/agac_* videolarının ayar için kullanılmayan kısmından
   (scripts/tune_hybrid.py ilk 300 kareyi kullanıyor; burada 300. kareden sonrası) her `--tree-step` karede bir kare.
   Yatay videolardan ayrıca dikey (9:16) kesitler alınır: hata veren test videosu dikeydi ve dallar kareyi dolduruyordu.
   Ayar kümesinin "diger" ölçüsüyle aynı sahneler olduğundan bu ölçü artık tam bağımsız değildir (rapora yazılmalı).
   Videolar Pexels lisanslıdır: çıktı yalnız yerel eğitim içindir, depoya eklenmez.

Örnek:
  python scripts/make_yolo_hard_examples.py
  yolo detect train data=data/yolo_gercek_zor1280.yaml model=runs/yolo/yolo11n_gercek_1280/weights/best.pt imgsz=1280 \\
       epochs=10 batch=6 optimizer=SGD lr0=0.001 warmup_epochs=1 close_mosaic=3 project=<proje>/runs/yolo name=...
Çıktı: data/yolo_zor1280/{images,labels}/train, data/yolo_zor1280/zor_liste.txt, data/yolo_gercek_zor1280.yaml
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.evaluate import is_hit  # noqa: E402

OUT = ROOT / "data" / "yolo_zor1280"
TRAIN_DIRS = ["yolo_hava", "yolo_negatif", "yolo_kus", "yolo_gercek"]
TREES = ["agac_alt_8101442", "agac_sogut_20177559", "agac_uzun_8573570", "agac_yaprak_3027204"]
TUNE_FRAMES = 300  # scripts/tune_hybrid.py:sequences


def read_labels(path, w, h):
    """-> drone kutuları [(x, y, w, h)] piksel."""
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5 and p[0] == "0":
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h))
    return out


def mine(model, args):
    hard, stats = [], Counter()
    for d in TRAIN_DIRS:
        imgs = sorted((ROOT / "data" / d / "images" / "train").glob("*.jpg"))
        for k in range(0, len(imgs), 64):
            chunk = imgs[k:k + 64]
            for p, r in zip(chunk, model.predict([str(q) for q in chunk], imgsz=args.imgsz, conf=args.conf,
                                                  device=args.device, verbose=False, batch=8)):
                h, w = r.orig_shape
                gts = read_labels(p.parent.parent.parent / "labels" / "train" / (p.stem + ".txt"), w, h)
                boxes = [(x1, y1, x2 - x1, y2 - y1) for (x1, y1, x2, y2), c in
                         zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()) if int(c) == 0]
                fn = sum(1 for g in gts if not is_hit(g, boxes))
                fp = sum(1 for b in boxes if not is_hit(b, gts))
                stats[(d, "goruntu")] += 1
                stats[(d, "fn")] += bool(fn)
                stats[(d, "fp")] += bool(fp)
                if fn or fp:
                    hard.append(p)
            print(f"{d}: {min(k + 64, len(imgs))}/{len(imgs)}", end="\r", flush=True)
        print(f"{d}: {stats[(d, 'goruntu')]} görüntü, kaçırılan drone olan {stats[(d, 'fn')]}, "
              f"yanlış kutu olan {stats[(d, 'fp')]}", flush=True)
    return hard


def trees(args):
    d_img, d_lab = OUT / "images" / "train", OUT / "labels" / "train"
    d_img.mkdir(parents=True, exist_ok=True)
    d_lab.mkdir(parents=True, exist_ok=True)
    n = 0
    for v in TREES:
        cap = cv2.VideoCapture(str(ROOT / "data" / "raw" / "negatif_web" / f"{v}.mp4"))
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i >= TUNE_FRAMES and (i - TUNE_FRAMES) % args.tree_step == 0:
                h, w = f.shape[:2]
                outs = [("", f)]
                if w > h:  # yatay: üç dikey 9:16 kesit (sol, orta, sağ)
                    cw = int(h * 9 / 16)
                    outs += [(f"_d{j}", f[:, x:x + cw]) for j, x in enumerate((0, (w - cw) // 2, w - cw))]
                for suf, img in outs:
                    name = f"agac_{v}_{i:05d}{suf}"
                    cv2.imwrite(str(d_img / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    (d_lab / f"{name}.txt").write_text("")
                    n += 1
            i += 1
        print(f"{v}: {i} kare, toplam arka plan {n}", flush=True)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_gercek_1280" / "weights" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.35, help="melezin çalışma eşiği")
    ap.add_argument("--repeat", type=int, default=2, help="zor görüntülerin liste dosyasına kaç kez yazılacağı")
    ap.add_argument("--tree-step", type=int, default=15)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    n_tree = trees(args)
    from ultralytics import YOLO
    hard = mine(YOLO(args.weights), args)
    lst = OUT / "zor_liste.txt"
    lst.write_text("".join(f"{p.as_posix()}\n" for p in hard for _ in range(args.repeat)))
    by = Counter(p.parts[-4] for p in hard)
    print(f"zor görüntü {len(hard)} ({dict(by)}), listede {len(hard) * args.repeat}; ağaç arka planı {n_tree}")
    base = (ROOT / "data" / "yolo_gercek_tum.yaml").read_text(encoding="utf-8")
    head, rest = base.split("val:", 1)
    head = head.replace("# Sıfırdan eğitim", "# Zor örnek ince ayarı (scripts/make_yolo_hard_examples.py); temel: sıfırdan eğitim", 1)
    head += f"  - {lst.as_posix()}\n  - {(OUT / 'images' / 'train').as_posix()}\n"
    (ROOT / "data" / "yolo_gercek_zor1280.yaml").write_text(head + "val:" + rest, encoding="utf-8")


if __name__ == "__main__":
    main()
