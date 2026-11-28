"""FBD-SV-2024 videolarından kuş (ve arka plan) kırpıntıları üret, manifest.csv'ye ekle.

Bölümleme (video bazında, aynı videonun kareleri iki bölüme düşmez):
  FBD train videoları -> %85 train, %15 val
  FBD val videoları   -> test

Ardışık kareler neredeyse aynı olduğundan her `--step` karede bir örnek alınır.
Her örnek karede ayrıca aday üreticinin bulduğu, hiçbir kuşla örtüşmeyen en fazla
`--neg-per-frame` aday arka plan olarak kaydedilir. Böylece arka plan sınıfı iki
veri setinden de gelir ve model "hangi veri setinden geldiğini" ezberleyemez.

Örnek:
  python scripts/make_bird_crops.py --step 3 --neg-per-frame 1
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.boxes import scale_box  # noqa: E402
from drone.candidates import CandidateGenerator  # noqa: E402
from drone.crops import crop_patch, overlaps_any  # noqa: E402
from drone.datasets import fbd_frames, fbd_videos  # noqa: E402
from drone.evaluate import background_clutter, background_tag, size_bin  # noqa: E402

FIELDS = ["path", "split", "label", "source", "image", "x", "y", "w", "h", "size_bin", "background"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--neg-per-frame", type=int, default=1)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--out", default=str(ROOT / "data" / "crops"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ccfg = cfg["crop"]
    gen = CandidateGenerator(cfg)
    rng = random.Random(args.seed)
    out = Path(args.out)
    manifest = out / "manifest.csv"

    rows = []
    if manifest.exists():  # önceki fbd kayıtlarını at, diğerlerini koru
        with open(manifest, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["source"] != "fbd"]

    train_vids = fbd_videos("train")
    rng.shuffle(train_vids)
    n_val = int(round(len(train_vids) * args.val_ratio))
    plan = [(v, "train", "val") for v in train_vids[:n_val]] + \
           [(v, "train", "train") for v in train_vids[n_val:]] + \
           [(v, "val", "test") for v in fbd_videos("val")]

    counts = {}
    for video, fbd_split, split in tqdm(plan, desc="video"):
        for idx, frame, birds in fbd_frames(video, fbd_split, step=args.step):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            name = f"fbd_{video}_{idx:06d}"
            for i, b in enumerate(birds):
                patch, _ = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                rel = Path(split) / "bird" / f"{name}_{i}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), patch)
                rows.append(dict(path=rel.as_posix(), split=split, label="bird", source="fbd", image=f"{video}_{idx:06d}",
                                 x=b[0], y=b[1], w=b[2], h=b[3], size_bin=size_bin(b),
                                 background=background_tag(background_clutter(gray, b))))
                counts[(split, "bird")] = counts.get((split, "bird"), 0) + 1

            if args.neg_per_frame <= 0:
                continue
            gen.reset()  # yalnız tek kare (top-hat) kaynağı
            cands, scale = gen(frame)
            negs = []
            for c in cands:
                b = scale_box(c.box, scale)
                _, region = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                if not overlaps_any(region, birds):
                    negs.append(b)
            rng.shuffle(negs)
            for j, b in enumerate(negs[: args.neg_per_frame]):
                patch, _ = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                rel = Path(split) / "background" / f"{name}_n{j}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), patch)
                rows.append(dict(path=rel.as_posix(), split=split, label="background", source="fbd",
                                 image=f"{video}_{idx:06d}", x=b[0], y=b[1], w=b[2], h=b[3], size_bin=size_bin(b),
                                 background=""))
                counts[(split, "background")] = counts.get((split, "background"), 0) + 1

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for k in sorted(counts):
        print(k, counts[k])
    print(f"manifest: {manifest} ({len(rows)} satır)")


if __name__ == "__main__":
    main()
