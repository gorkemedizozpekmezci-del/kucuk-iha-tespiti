"""DUT Anti-UAV'dan sınıflandırıcı için kırpıntı veri seti üret (H1).

- drone      : her etiket kutusundan bir kırpıntı
- background : aday üreticinin bulduğu, hiçbir drone ile örtüşmeyen adaylar
               (sistemin gerçekte karşılaşacağı "zor negatifler")

DUT'un kendi train/val/test bölümü korunur; aynı görüntüden kırpıntılar farklı
bölümlere düşmez (veri sızıntısı olmaz).

Çıktı:
  data/crops/<bolum>/<sinif>/<ad>.png
  data/crops/manifest.csv

Örnek:
  python scripts/make_crops.py --splits train val test --neg-per-image 3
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
from drone.datasets import dut_detection  # noqa: E402
from drone.evaluate import background_clutter, background_tag, size_bin  # noqa: E402

FIELDS = ["path", "split", "label", "source", "image", "x", "y", "w", "h", "size_bin", "background"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--neg-per-image", type=int, default=3, help="görüntü başına en fazla arka plan kırpıntısı")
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
    existing = []
    if manifest.exists():  # yeniden üretilmeyen kayıtları koru (diğer bölümler ve diğer kaynaklar, ör. fbd)
        with open(manifest, newline="", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if not (r["split"] in args.splits and r["source"] == "dut")]
    rows = list(existing)

    for split in args.splits:
        counts = {"drone": 0, "background": 0}
        for img_path, gts in tqdm(list(dut_detection(split)), desc=split):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            stem = img_path.stem

            for i, g in enumerate(gts):
                patch, _ = crop_patch(frame, g, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                rel = Path(split) / "drone" / f"dut_{stem}_{i}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), patch)
                rows.append(dict(path=rel.as_posix(), split=split, label="drone", source="dut", image=stem,
                                 x=g[0], y=g[1], w=g[2], h=g[3], size_bin=size_bin(g),
                                 background=background_tag(background_clutter(gray, g))))
                counts["drone"] += 1

            gen.reset()
            cands, scale = gen(frame)
            negs = []
            for c in cands:
                b = scale_box(c.box, scale)
                _, region = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                if not overlaps_any(region, gts):
                    negs.append(b)
            rng.shuffle(negs)
            for j, b in enumerate(negs[: args.neg_per_image]):
                patch, _ = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                rel = Path(split) / "background" / f"dut_{stem}_n{j}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), patch)
                rows.append(dict(path=rel.as_posix(), split=split, label="background", source="dut", image=stem,
                                 x=b[0], y=b[1], w=b[2], h=b[3], size_bin=size_bin(b), background=""))
                counts["background"] += 1
        print(f"{split}: {counts}")

    out.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"manifest: {manifest} ({len(rows)} satır)")


if __name__ == "__main__":
    main()
