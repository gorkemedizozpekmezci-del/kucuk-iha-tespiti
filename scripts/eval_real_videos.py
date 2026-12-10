"""Etiketsiz gerçek videolarda nitel test (ör. data/raw/pexels: gece, akşam, bulutlu).

Yer gerçeği olmadığı için duyarlılık ölçülemez. Her video için şunlar raporlanır:
  - onaylı tespit bulunan karelerin oranı (drone videonun hemen her karesinde görünüyorsa duyarlılığa yakın bir gösterge)
  - kare başına onaylı tespit sayısı (1'in çok üstündeyse yanlış alarm var demektir)
  - algılanan görüş koşulu (iyileştirme açıksa)
  - eşit aralıklı 4 örnek kare, işaretli: outputs/real/<ad>.jpg
Sonuçlar gözle doğrulanmalıdır.

Örnek:
  python scripts/eval_real_videos.py --videos "data/raw/pexels/*.mp4" --tag cnn3mb
  python scripts/eval_real_videos.py --run runs/cnn3mb_hava --enhance auto --tag hava
"""
import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.detector import Detector  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402

OUT = ROOT / "outputs" / "real"


def draw(frame, cands, dets, conf, title):
    vis = frame.copy()
    lw = max(1, round(frame.shape[1] / 900))
    for b in cands:
        x, y, w, h = (int(v) for v in b)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (150, 150, 150), lw)
    cset = {tuple(b) for b, _ in conf}
    for d in dets:
        x, y, w, h = (int(v) for v in d.box)
        col = (0, 0, 255) if tuple(d.box) in cset else (0, 220, 255)
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 3 * lw)
        cv2.putText(vis, f"{d.prob:.2f}", (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * lw, col, 2 * lw)
    s = 480 / max(vis.shape[:2])
    vis = cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
    tile = np.full((480, 480, 3), 30, np.uint8)
    tile[:vis.shape[0], :vis.shape[1]] = vis
    cv2.rectangle(tile, (0, 452), (480, 480), (20, 20, 20), -1)
    cv2.putText(tile, title, (6, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    return tile


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default=str(ROOT / "data" / "raw" / "pexels" / "*.mp4"))
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--enhance", default="", help="auto | gece | sis | yagis | off (boş = ayar dosyasındaki gibi)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--motion-min", type=float, default=0.75)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.enhance:
        cfg.setdefault("enhance", {})
        cfg["enhance"]["enabled"] = args.enhance != "off"
        if args.enhance != "off":
            cfg["enhance"]["mode"] = args.enhance
    det = Detector(cfg, args.run, "opencv", "cpu", 4, args.threshold, 0.5,
                   None if args.motion_min < 0 else args.motion_min)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(args.videos)):
        name = Path(path).stem
        cap = cv2.VideoCapture(path)
        n = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT), args.max_frames))
        picks = set(np.linspace(5, n - 1, 4).astype(int))
        det.reset()
        tf = TemporalFilter(5, 3)
        frames_with, total_conf, conds, tiles = 0, 0, Counter(), []
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            dets, _, cands = det(frame)
            conf = tf([(d.box, d.prob) for d in dets])
            frames_with += bool(conf)
            total_conf += len(conf)
            conds[det.gen.condition] += 1
            if i in picks:
                tiles.append(draw(frame, cands, dets, conf, f"{name[:30]} kare {i} | {det.gen.condition}"))
        cap.release()
        cv2.imwrite(str(OUT / f"{args.tag}_{name}.jpg"), np.hstack(tiles))
        row = {"video": name, "kare": i + 1, "onayli_kare_orani": frames_with / (i + 1),
               "kare_basina_onayli": total_conf / (i + 1), "gorus": dict(conds)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (OUT / f"{args.tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
