"""Uçtan uca hız ölçümü (H4: CPU'da 640x480 videoda >= 15 FPS).

DUT takip videolarından kareler 640x480'e ölçeklenir, dedektör kare kare
çalıştırılır; aşama bazında ortalama süre ve FPS raporlanır. Kare okuma ve
ölçekleme süreye dahil edilmez (kamera akışında kare zaten hazır gelir).

Örnekler:
  python scripts/bench_pipeline.py --run runs/cnn2 --backend torch --threads 4
  python scripts/bench_pipeline.py --run runs/cnn2_small --backend opencv --threads 4
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.datasets import dut_tracking  # noqa: E402
from drone.detector import Detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--backend", default="torch", choices=["torch", "opencv", "ort"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--videos", default="video13,video04", help="sabit + hareketli kamera")
    ap.add_argument("--frames", type=int, default=150, help="video başına ölçülen kare")
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--hybrid", help="melez: YOLO11n ağırlıkları (Ultralytics), bizim hattın ardından çalışır")
    ap.add_argument("--yolo-device", default="cpu", help="melezde YOLO11n cihazı: cpu ya da 0 (GPU)")
    ap.add_argument("--set", action="append", help="aday ayarı üzerine yaz: bolum.anahtar=deger")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    for it in args.set or []:
        key, val = it.split("=", 1)
        *path, last = key.split(".")
        d = cfg
        for p in path:
            d = d[p]
        d[last] = yaml.safe_load(val)
    cv2.setNumThreads(args.threads)
    W, H = (int(v) for v in args.size.split("x"))
    det = Detector(cfg, args.run, args.backend, args.device, args.threads)

    yolo = None
    if args.hybrid:  # melez: bizim hat + YOLO11n, art arda (aynı iş parçacığı)
        import torch
        from drone.hybrid import YoloDetector
        torch.set_num_threads(args.threads)
        yolo = YoloDetector(args.hybrid, device=args.yolo_device)
    stats = {k: [] for k in ("aday", "kırpma", "cnn", "toplam", "n_aday", "yolo", "melez")}
    for v in args.videos.split(","):
        det.reset()
        frames = [cv2.resize(cv2.imread(str(p)), (W, H), interpolation=cv2.INTER_AREA)
                  for p, _ in list(dut_tracking(v))[: args.frames + 5]]
        for i, f in enumerate(frames):
            det(f)
            ty = 0.0
            if yolo is not None:
                t0 = time.perf_counter()
                yolo(f)
                ty = time.perf_counter() - t0
            if i >= 5:  # ilk kareler ısınma
                for k in ("aday", "kırpma", "cnn", "toplam", "n_aday"):
                    stats[k].append(det.timings[k])
                stats["yolo"].append(ty)
                stats["melez"].append(det.timings["toplam"] + ty)

    m = {k: float(np.mean(v)) for k, v in stats.items()}
    print(f"{Path(args.run).name} | {args.backend} | {args.threads} iş parçacığı | {W}x{H} | {len(stats['toplam'])} kare")
    print(f"  aday {1000 * m['aday']:6.1f} ms | kırpma {1000 * m['kırpma']:5.1f} ms | cnn {1000 * m['cnn']:6.1f} ms "
          f"| toplam {1000 * m['toplam']:6.1f} ms -> {1 / m['toplam']:5.1f} FPS | ort. {m['n_aday']:.1f} aday")
    if yolo is not None:
        print(f"  melez: YOLO11n ({args.yolo_device}) {1000 * m['yolo']:6.1f} ms | bizim + YOLO {1000 * m['melez']:6.1f} ms "
              f"-> {1 / m['melez']:5.1f} FPS")


if __name__ == "__main__":
    main()
