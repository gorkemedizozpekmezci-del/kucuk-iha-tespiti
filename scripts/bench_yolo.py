"""YOLO'nun CPU hızı (H4 karşılaştırması). bench_pipeline.py ile aynı kareler ve aynı kurallar:
DUT takip videolarından kareler 640x480'e ölçeklenir, ilk 5 kare ısınma, kare okuma süreye dahil değil.
Süre = model.predict çağrısının tamamı (ön işleme + çıkarım + NMS).

Arka uçlar:
  torch : Ultralytics PyTorch modeli (best.pt). Ultralytics ilk predict'te torch iş parçacığı sayısını
          kendisi değiştirdiği (8'e) için ısınmadan sonra --threads değerine geri alınır.
  onnx  : aynı ağırlıkların ONNX'i (best.onnx, yoksa üretilir), doğrudan ONNX Runtime oturumuyla; iş parçacığı
          sayısı denetlenebilsin diye ön işleme (BGR->RGB, /255) ve NMS burada yazılı (Ultralytics varsayılanları:
          IoU 0,7, sınıf bazında).

Örnek:
  python scripts/bench_yolo.py --backend torch --threads 4
  python scripts/bench_yolo.py --backend onnx --threads 4
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.datasets import dut_tracking  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_hava_kus" / "weights" / "best.pt"))
    ap.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--videos", default="video13,video04")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--size", default="640x480")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # eksik paketi kendiliğinden pip ile kurmasın
    from ultralytics import YOLO

    weights = Path(args.weights)
    if args.backend == "onnx":
        onnx = weights.with_suffix(".onnx")
        if not onnx.exists() or onnx.stat().st_mtime < weights.stat().st_mtime:
            YOLO(str(weights)).export(format="onnx", imgsz=args.imgsz, dynamic=True, simplify=False)
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name

        def predict(f):
            x = cv2.dnn.blobFromImage(f, 1 / 255.0, swapRB=True)  # 640x480 zaten 32'nin katı
            out = sess.run(None, {inp: x})[0][0].T            # (N, 4 + sınıf)
            scores = out[:, 4:]
            cls = scores.argmax(1)
            conf = scores[np.arange(len(cls)), cls]
            keep = conf >= args.conf
            xywh, conf, cls = out[keep, :4], conf[keep], cls[keep]
            boxes = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, 2:]]
            idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(), args.conf, 0.7)                 if len(conf) else []
            return len(idx)
    else:
        model = YOLO(str(weights))

        def predict(f):
            return len(model.predict(f, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)[0].boxes)

    W, H = (int(v) for v in args.size.split("x"))
    times, n_det = [], []
    for v in args.videos.split(","):
        frames = [cv2.resize(cv2.imread(str(p)), (W, H), interpolation=cv2.INTER_AREA)
                  for p, _ in list(dut_tracking(v))[: args.frames + 5]]
        for i, f in enumerate(frames):
            if i == 1:
                torch.set_num_threads(args.threads)  # Ultralytics'in değiştirdiğini geri al
            t0 = time.perf_counter()
            n = predict(f)
            dt = time.perf_counter() - t0
            if i >= 5:
                times.append(dt)
                n_det.append(n)
    m = float(np.mean(times))
    size_mb = weights.stat().st_size / 2 ** 20
    print(f"YOLO {weights.parent.parent.name} | {args.backend} | {args.threads} iş parçacığı | {W}x{H} | "
          f"{len(times)} kare | best.pt {size_mb:.1f} MB")
    print(f"  toplam {1000 * m:6.1f} ms (medyan {1000 * float(np.median(times)):.1f}) -> {1 / m:5.1f} FPS "
          f"| ort. {np.mean(n_det):.2f} tespit | torch iş parçacığı {torch.get_num_threads()}")


if __name__ == "__main__":
    main()
