"""YOLO11n için zor negatif madenciliği: YOLO'nun yanlış alarm verdiği takip karelerini gerçek etiketleriyle eğitime ekler.

Sabit nesne ve sürü kurallarından sonra test videolarındaki yanlış alarmların çoğu YOLO11n'den geliyor (temiz test
videolarında onaylı yanlış alarmların %92'si). CNN'de işe yarayan yöntemin aynısı: model tam hatta (her kare, yapay
hava dahil) çalıştırılır, drone etiketine denk gelmeyen kutu (conf >= `--conf`, çalışma eşiği) içeren kareler alınır.
Kare gerçek drone etiketiyle (sınıf 0) yazılır; YOLO hem yanlış kutuyu bastırmayı hem drone'u bulmayı aynı karede görür.
Drone'un görünmediği karelerde etiket dosyası boştur (arka plan görüntüsü).

Kaynak: hiçbir testte kullanılmayan DUT takip videoları (CNN madenciliğiyle aynı: scripts/mine_hard_negatives.py).
Her video bir kez temiz, `--passes` kez yapay havayla işlenir (tür sırayla dönüşümlü, şiddet rastgele, video boyunca
aynı benzetim). Bir video tek başına seti doldurmasın diye video ve geçiş başına en çok `--cap` kare.
Ayar videolarındaki ham YOLO yanlış alarmı (her 3. kare, 3889 kare): temiz 75, sis-3 250, gece-2 314, yağmur-3 205,
kar-3 251 kare; çoğu video15'te.

Örnek:
  python scripts/make_yolo_hard_negatives.py
  yolo detect train data=data/yolo_hava_kus_zor.yaml model=runs/yolo/yolo11n_hava_kus/weights/best.pt epochs=6 \\
       batch=32 optimizer=SGD lr0=0.001 warmup_epochs=1 close_mosaic=2 project=<proje>/runs/yolo name=yolo11n_zor
Çıktı: data/yolo_zor/{images,labels}/{train,val}
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.datasets import dut_tracking  # noqa: E402
from drone.evaluate import is_hit  # noqa: E402
from drone.weather import KINDS, WeatherSim  # noqa: E402

OUT = ROOT / "data" / "yolo_zor"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_hava_kus" / "weights" / "best.pt"))
    ap.add_argument("--videos", default="video09,video10,video11,video12,video14,video15,video17,video18",
                    help="hiçbir testte kullanılmayan DUT takip videoları")
    ap.add_argument("--val", default="video18", help="bunlar doğrulama bölümüne")
    ap.add_argument("--passes", type=int, default=2, help="temiz geçişe ek, yapay havalı geçiş sayısı")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--cap", type=int, default=60, help="video ve geçiş başına en çok kare")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    rng = np.random.default_rng(args.seed)
    if OUT.exists():
        shutil.rmtree(OUT)
    videos, val = args.videos.split(","), set(args.val.split(","))
    counts = {}
    for k in range(args.passes + 1):
        for vi, v in enumerate(videos):
            split = "val" if v in val else "train"
            if k == 0:
                sim, tag = None, "temiz"
            else:
                kind = KINDS[(vi + k) % len(KINDS)]
                sev = int(rng.integers(1, 4))
                sim, tag = WeatherSim(kind, sev, seed=int(rng.integers(1 << 31))), f"{kind}{sev}"
            cand = []
            for i, (p, gts) in enumerate(dut_tracking(v)):
                frame = cv2.imread(str(p))
                if sim is not None:
                    frame = sim(frame)  # benzetim her karede çalışır (yağış / kar durumu kare kare ilerler)
                if i % args.step:
                    continue
                r = model.predict(frame, imgsz=640, conf=args.conf, device=args.device, verbose=False)[0]
                fp = [b for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())
                      if int(c) == 0 for b in [(int(x1), int(y1), int(x2 - x1), int(y2 - y1))] if not is_hit(b, gts)]
                if fp:
                    cand.append((i, frame, gts))
            if len(cand) > args.cap:  # eşit aralıklı alt örnek: videonun her yerinden
                idx = np.linspace(0, len(cand) - 1, args.cap).round().astype(int)
                cand = [cand[j] for j in idx]
            for i, frame, gts in cand:
                name = f"trk_{v}_p{k}_{tag}_{i:05d}"
                d_img, d_lab = OUT / "images" / split, OUT / "labels" / split
                d_img.mkdir(parents=True, exist_ok=True)
                d_lab.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d_img / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                H, W = frame.shape[:2]
                lines = [f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}" for x, y, w, h in gts]
                (d_lab / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            counts[(split, tag)] = counts.get((split, tag), 0) + len(cand)
            print(f"{v} geçiş {k} ({tag}): {len(cand)} kare", flush=True)
    for split in ("train", "val"):
        n = sum(c for (s, _), c in counts.items() if s == split)
        print(f"{split}: {n} kare")


if __name__ == "__main__":
    main()
