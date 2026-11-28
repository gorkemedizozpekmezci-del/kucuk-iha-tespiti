"""Bir modelin test kırpıntılarındaki tahminlerini kaynak / sınıf / arka plan grubuna göre dök.

Asıl amaç: gökyüzündeki (sade arka plan) kuşlara model ne diyor?

Örnek:
  python scripts/probe_cnn.py --run runs/cnn3
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drone.data import CropDataset, eval_transform  # noqa: E402
from eval_cnn import load_model, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, _ = load_model(args.run, device)
    ds = CropDataset(args.split, classes, eval_transform())
    pred = predict(model, ds, device).argmax(1)
    meta = ds.meta.assign(pred=[classes[p] for p in pred])
    meta["background"] = meta["background"].fillna("-")
    print(f"{Path(args.run).name} | {args.split}")
    print(f"{'gerçek':>10} {'kaynak':>9} {'arka plan':>10} {'adet':>6} | " + " ".join(f"{'→' + c:>11}" for c in classes))
    for (lab, src, bg), sub in meta.groupby(["label", "source", "background"]):
        frac = " ".join(f"{(sub['pred'] == c).mean():>11.3f}" for c in classes)
        print(f"{lab:>10} {src:>9} {bg:>10} {len(sub):>6} | {frac}")


if __name__ == "__main__":
    main()
