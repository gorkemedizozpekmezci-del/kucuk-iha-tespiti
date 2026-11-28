"""Aday üretimini DUT Anti-UAV üzerinde değerlendir (H2: yakalama oranı ve aday sayısı).

Örnekler:
  python scripts/eval_candidates.py --dataset det --split val --limit 500
  python scripts/eval_candidates.py --dataset trk --videos video03,video16 --stride 2
  python scripts/eval_candidates.py --dataset det --split val --set tophat.se_size=31
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.boxes import scale_box  # noqa: E402
from drone.candidates import CandidateGenerator  # noqa: E402
from drone.datasets import dut_detection, dut_tracking, dut_tracking_videos  # noqa: E402
from drone.evaluate import RecallMeter, background_clutter, background_tag  # noqa: E402


def apply_overrides(cfg, items):
    """--set bolum.anahtar=deger biçimindeki ayarları uygula."""
    for it in items or []:
        key, val = it.split("=", 1)
        *path, last = key.split(".")
        d = cfg
        for p in path:
            d = d[p]
        d[last] = yaml.safe_load(val)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["det", "trk"], default="det")
    ap.add_argument("--split", default="val")
    ap.add_argument("--videos", default="all", help="virgülle ayrılmış video adları veya all")
    ap.add_argument("--limit", type=int, default=0, help="det: en fazla bu kadar görüntü (eşit aralıklı)")
    ap.add_argument("--stride", type=int, default=1, help="trk: her n. karede ölç (hareket için tüm kareler işlenir)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--set", action="append", help="ayar üzerine yaz: bolum.anahtar=deger")
    args = ap.parse_args()

    cfg = apply_overrides(yaml.safe_load(open(args.config, encoding="utf-8")), args.set)
    gen = CandidateGenerator(cfg)
    meter, t_total, n_frames = RecallMeter(), 0.0, 0

    def process(img_path, gt, measure):
        nonlocal t_total, n_frames
        frame = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        cands, scale = gen(frame)
        t_total += time.perf_counter() - t0
        n_frames += 1
        if measure:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            tags = [background_tag(background_clutter(gray, b)) for b in gt]
            meter.update(gt, [scale_box(c.box, scale) for c in cands], tags)

    if args.dataset == "det":
        items = list(dut_detection(args.split))
        if args.limit and args.limit < len(items):
            step = len(items) / args.limit
            items = [items[int(i * step)] for i in range(args.limit)]
        for img, gt in items:
            gen.reset()  # bağımsız görüntüler: yalnız top-hat kaynağı çalışır
            process(img, gt, True)
        title = f"DUT tespit / {args.split} ({len(items)} görüntü)"
    else:
        videos = dut_tracking_videos() if args.videos == "all" else args.videos.split(",")
        for v in videos:
            gen.reset()
            for i, (img, gt) in enumerate(dut_tracking(v)):
                process(img, gt, i > 0 and i % args.stride == 0)
        title = f"DUT takip / {','.join(videos) if len(videos) <= 4 else str(len(videos)) + ' video'}"

    meter.print(title)
    print(f"ortalama süre: {1000 * t_total / n_frames:.1f} ms/kare ({n_frames / t_total:.1f} FPS, okuma hariç)")


if __name__ == "__main__":
    main()
