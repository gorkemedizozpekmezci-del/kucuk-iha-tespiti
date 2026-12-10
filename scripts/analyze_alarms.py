"""Yanlış alarm çözümlemesi: bizim sistemin tespitlerini doğru / yanlış diye ayırıp her tespit için
basit öznitelikler kaydeder. Amaç, sabit bitki örtüsü alarmlarını gerçek drone'dan ayıracak bir
koşul bulmak.

Kümeler: DUT takip videoları (doğru + yanlış tespit) ve FBD test videoları (drone yok, hepsi yanlış).

Öznitelikler (işlenmiş, 960 px genişlikteki gri görüntüde):
  sky_ring   : kutunun çevresindeki halkada gökyüzü maskesi oranı
  mot_in     : kutu içinde ardışık kare farkının ortalaması |I_t - I_{t-1}|
  mot_ring   : kutunun çevresindeki halkada aynı farkın ortalaması
  stat5/10/25: aynı yerde (merkez farkı <= max(3, 0,25 x uzun kenar)) 5 / 10 / 25 kare önce de tespit var mı
  conf       : zamansal doğrulama (3/5) tespiti onaylıyor mu

Çıktı: outputs/alarms.csv
"""
import argparse
import csv
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.candidates import ring_ratio  # noqa: E402
from drone.datasets import dut_tracking, fbd_frames  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.evaluate import is_hit  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402

LAGS = (5, 10, 25)


def ring_mean(img, box, pad=1.0):
    x, y, w, h = box
    H, W = img.shape
    px, py = int(w * pad) + 2, int(h * pad) + 2
    x0, y0, x1, y1 = max(x - px, 0), max(y - py, 0), min(x + w + px, W), min(y + h + py, H)
    outer = img[y0:y1, x0:x1].astype(np.float64)
    inner = img[max(y, 0):min(y + h, H), max(x, 0):min(x + w, W)].astype(np.float64)
    n = outer.size - inner.size
    return float((outer.sum() - inner.sum()) / n) if n > 0 else 0.0


def box_mean(img, box):
    x, y, w, h = box
    H, W = img.shape
    p = img[max(y, 0):min(y + h, H), max(x, 0):min(x + w, W)]
    return float(p.mean()) if p.size else 0.0


def run_video(det, frames, set_name, video, writer):
    det.reset()
    tf = TemporalFilter(5, 3)
    hist = deque(maxlen=max(LAGS) + 1)  # her kare için tespit merkezleri
    for idx, frame, gts in frames:
        prev = det.gen.prev_gray
        dets, _, _ = det(frame)
        gray, sky = det.gen.debug["gray"], det.gen.debug.get("sky")
        s = gray.shape[1] / frame.shape[1]
        diff = cv2.absdiff(gray, prev) if prev is not None and prev.shape == gray.shape else None
        confirmed = {tuple(b) for b, _ in tf([(d.box, d.prob) for d in dets])}
        centers = [(d.box[0] + d.box[2] / 2, d.box[1] + d.box[3] / 2) for d in dets]
        for d, (cx, cy) in zip(dets, centers):
            bp = tuple(int(round(v * s)) for v in d.box)
            r = max(3.0, 0.25 * max(d.box[2], d.box[3]))
            stat = {}
            for lag in LAGS:
                if len(hist) >= lag:
                    stat[lag] = int(any((x - cx) ** 2 + (y - cy) ** 2 <= r * r for x, y in hist[-lag]))
                else:
                    stat[lag] = -1
            writer.writerow(dict(
                set=set_name, video=video, frame=idx, tp=int(is_hit(d.box, gts)), prob=round(d.prob, 4),
                source=d.source, size=max(d.box[2], d.box[3]),
                sky_ring=round(ring_ratio(sky, bp), 3) if sky is not None else -1,
                mot_in=round(box_mean(diff, bp), 2) if diff is not None else -1,
                mot_ring=round(ring_mean(diff, bp), 2) if diff is not None else -1,
                stat5=stat[5], stat10=stat[10], stat25=stat[25], conf=int(tuple(d.box) in confirmed)))
        hist.append(centers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--trk-videos", default="video03,video05,video13,video16,video19,video20")
    ap.add_argument("--trk-max-frames", type=int, default=400)
    ap.add_argument("--fbd-split", default="test", choices=["test", "train"],
                    help="test: FBD val videoları (ölçüm); train: bizim train bölümündeki FBD videoları (eşik ayarı)")
    ap.add_argument("--fbd-max-videos", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "alarms.csv"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml", encoding="utf-8"))
    det = Detector(cfg, args.run, "opencv", "cpu", 4, 0.5, 0.5)
    fields = ["set", "video", "frame", "tp", "prob", "source", "size", "sky_ring", "mot_in", "mot_ring",
              "stat5", "stat10", "stat25", "conf"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for v in args.trk_videos.split(","):
            items = list(dut_tracking(v))[: args.trk_max_frames]
            run_video(det, ((i, cv2.imread(str(p)), g) for i, (p, g) in enumerate(items)), "trk", v, w)
            print("trk", v, flush=True)
        with open(ROOT / "data" / "crops" / "manifest.csv", newline="", encoding="utf-8") as mf:
            videos = sorted({r["image"].rsplit("_", 1)[0] for r in csv.DictReader(mf)
                             if r["source"] == "fbd" and r["split"] == args.fbd_split})
        if args.fbd_max_videos:
            videos = videos[:: max(1, len(videos) // args.fbd_max_videos)][: args.fbd_max_videos]
        fbd_sub = "val" if args.fbd_split == "test" else "train"
        for v in videos:
            run_video(det, ((i, fr, []) for i, fr, _ in fbd_frames(v, fbd_sub, step=1)), "fbd", v, w)
        print("fbd", len(videos), "video", flush=True)


if __name__ == "__main__":
    main()
