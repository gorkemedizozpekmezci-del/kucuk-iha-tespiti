"""Mendeley "Drone vs. Bird" veri setinden kırpıntı üret, manifest.csv'ye ekle.

Veri seti hakkında (bkz. docs/deney_notlari.md):
  - Eğitim bölümü ağır artırılmış mozaiklerden oluşuyor; kullanılmaz.
  - Yalnız temiz valid + test bölümleri (2.629 görüntü, 640x640) kullanılır.
  - Etiketlerdeki sınıf numaraları güvenilmez; sınıf dosya adından alınır:
    "B..." = kuş, "D..." = drone.
  - Etiketler YOLO biçiminde, bazıları kutu (5 değer) bazıları çokgen; çokgen kapsayan kutuya çevrilir.
  - Aynı videodan gelen kareler tekrar ediyor. Sızıntıyı önlemek için kareler algısal özetle
    (dHash, 8x8 parlaklık farkı imzası) gruplanır ve her grup tek parça hâlinde train / val / test'e atanır.

Örnek:
  python scripts/make_mendeley_crops.py
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.boxes import scale_box  # noqa: E402
from drone.candidates import CandidateGenerator  # noqa: E402
from drone.crops import crop_patch, overlaps_any  # noqa: E402
from drone.evaluate import background_clutter, background_tag, size_bin  # noqa: E402

FIELDS = ["path", "split", "label", "source", "image", "x", "y", "w", "h", "size_bin", "background"]
MEND_DIR = ROOT / "data" / "raw" / "mendeley" / "Dataset"


def read_yolo(txt, W, H):
    """YOLO kutu ya da çokgen satırları -> [(x, y, w, h)] piksel."""
    boxes = []
    if not txt.exists():
        return boxes
    for ln in txt.read_text().split("\n"):
        v = ln.split()
        if len(v) < 5:
            continue
        vals = list(map(float, v[1:]))
        if len(vals) == 4:
            cx, cy, w, h = vals
            x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:
            xs, ys = vals[0::2], vals[1::2]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        x0, y0 = max(0, int(x0 * W)), max(0, int(y0 * H))
        x1, y1 = min(W, int(round(x1 * W))), min(H, int(round(y1 * H)))
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    return boxes


def dhash(img):
    """64 bitlik fark özeti: 9x8 gri küçültme, yatay komşu karşılaştırması."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def group_near_duplicates(hashes, max_dist):
    """Hamming uzaklığı <= max_dist olan kareleri birleşim-bul ile aynı gruba koy."""
    n = len(hashes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    H = np.array(hashes, dtype=np.uint8)
    for i in range(n):
        d = np.count_nonzero(H[i + 1:] != H[i], axis=1)
        for j in np.nonzero(d <= max_dist)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[a] = b
    return [find(i) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", default="0.6,0.15,0.25", help="train,val,test oranları (grup bazında)")
    ap.add_argument("--hash-dist", type=int, default=10)
    ap.add_argument("--neg-per-image", type=int, default=1)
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

    items = []
    for sub in ("valid", "test"):
        for img in sorted((MEND_DIR / sub / "images").glob("*.jpg")):
            prefix = img.stem.split(" ")[0]
            label = {"B": "bird", "D": "drone"}.get(prefix[:1])
            if label:
                items.append((sub, img, label))
    frames = [cv2.imread(str(p)) for _, p, _ in items]
    groups = group_near_duplicates([dhash(f) for f in frames], args.hash_dist)
    uniq = sorted(set(groups))
    rng.shuffle(uniq)
    r = [float(x) for x in args.ratios.split(",")]
    n_tr, n_va = int(len(uniq) * r[0]), int(len(uniq) * r[1])
    split_of = {g: ("train" if k < n_tr else "val" if k < n_tr + n_va else "test") for k, g in enumerate(uniq)}
    print(f"{len(items)} görüntü, {len(uniq)} benzerlik grubu (en büyük grup {max(np.bincount(groups))} kare)")

    rows = []
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as f:
            rows = [row for row in csv.DictReader(f) if row["source"] != "mendeley"]

    counts = {}
    for (sub, img_path, label), frame, g in zip(items, frames, groups):
        split = split_of[g]
        H, W = frame.shape[:2]
        gts = read_yolo(MEND_DIR / sub / "labels" / (img_path.stem + ".txt"), W, H)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        name = f"mend_{sub}_{img_path.stem.replace(' ', '').replace('(', '_').replace(')', '')}"
        for i, b in enumerate(gts):
            patch, _ = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
            rel = Path(split) / label / f"{name}_{i}.png"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / rel), patch)
            rows.append(dict(path=rel.as_posix(), split=split, label=label, source="mendeley", image=f"{name}|g{g}",
                             x=b[0], y=b[1], w=b[2], h=b[3], size_bin=size_bin(b),
                             background=background_tag(background_clutter(gray, b))))
            counts[(split, label)] = counts.get((split, label), 0) + 1
        if args.neg_per_image > 0 and gts:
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
                rel = Path(split) / "background" / f"{name}_n{j}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), patch)
                rows.append(dict(path=rel.as_posix(), split=split, label="background", source="mendeley",
                                 image=f"{name}|g{g}", x=b[0], y=b[1], w=b[2], h=b[3], size_bin=size_bin(b), background=""))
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
