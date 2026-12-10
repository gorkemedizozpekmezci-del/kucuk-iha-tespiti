"""Drone olmayan videolardan zor negatif kırpıntıları üret, manifest.csv'ye ekle (kaynak `--source`, varsayılan "yerel").

Neden: CNN'in arka plan sınıfı yalnız dış mekân adaylarından (gökyüzü, bulut, bina, ağaç) oluşuyordu. Hiç görmediği
bir sahnede (oda, yüz) küçük koyu lekeleri, ör. gözbebeğini, yüksek olasılıkla drone sanıyordu. Bu betik böyle
videolarda tam tespit hattını (aday üretimi + hareket + CNN) çalıştırır ve her `--step` karede bir:
  - CNN'in drone olasılığı >= `--hard-thr` olan adaylardan en çok `--hard-per-frame` tanesini (zor negatif),
  - kalan adaylardan rastgele `--easy-per-frame` tanesini
kırpıntı olarak kaydeder. Zor adayların etiketi `--hard-label` (varsayılan arka plan); kuş videolarında "bird"
verilir, çünkü orada drone sanılan adaylar kuştur. Kolay adaylar her zaman arka plandır. Videolarda drone olmadığı
varsayılır (kaydı alan / indiren bunu doğrulamalı). Her kaynak ayrı yönetilir: yeniden çalıştırmak yalnız aynı
kaynağın eski kayıtlarını siler.

Bölümleme video bazında: --train videoları eğitim; --val videoları doğrulama. --val verilmezse her eğitim videosunun
son `--val-tail` kısmı (aradaki 2 sn atlanarak) doğrulamaya gider. Test videoları buraya verilmez; yanlış alarm
ölçümü için ayrı tutulur (scripts/eval_real_videos.py).

Örnek:
  python scripts/make_negative_crops.py --train data/raw/negatif/oda_1.mp4 --val data/raw/negatif/oda_2.mp4
  python scripts/make_negative_crops.py --source kus --hard-label bird --run models/cnn3mb_negatif          --train data/raw/negatif_web/kus_suru_4044339.mp4 data/raw/negatif_web/kus_guvercin_4457022.mp4
"""
import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.crops import crop_patch  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.evaluate import size_bin  # noqa: E402

FIELDS = ["path", "split", "label", "source", "image", "x", "y", "w", "h", "size_bin", "background"]


def mine(det, video, plan_split, args, rng, out, ccfg):
    src = args.source
    """plan_split(i, n) -> bölüm adı ya da None (atla)."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stem = Path(video).stem.replace(" ", "_")
    det.gen.reset()
    rows, i, stats = [], -1, {"kare": 0, "zor": 0, "kolay": 0}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        _, probs, boxes = det(frame)  # her kare işlenir: kare farkı (hareket adayları) için
        split = plan_split(i, n)
        if split is None or i % args.step:
            continue
        stats["kare"] += 1
        p = [float(pr[det.drone_idx]) for pr in probs]
        order = sorted(range(len(boxes)), key=lambda j: -p[j])
        hard = [j for j in order if p[j] >= args.hard_thr][: args.hard_per_frame]
        rest = [j for j in order if j not in hard]
        rng.shuffle(rest)
        easy = rest[: args.easy_per_frame]
        for kind, idxs in (("zor", hard), ("kolay", easy)):
            for j in idxs:
                b = tuple(int(v) for v in boxes[j])
                if b[2] <= 0 or b[3] <= 0:
                    continue
                patch, _ = crop_patch(frame, b, ccfg["pad_ratio"], ccfg["min_size"], ccfg["out_size"])
                label = args.hard_label if kind == "zor" else "background"
                rel = Path(split) / label / f"{src}_{stem}_{i:06d}_{j}{'z' if kind == 'zor' else 'k'}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), patch)
                rows.append(dict(path=rel.as_posix(), split=split, label=label, source=src,
                                 image=f"{stem}_{i:06d}", x=b[0], y=b[1], w=b[2], h=b[3], size_bin=size_bin(b),
                                 background=""))
                stats[kind] += 1
    cap.release()
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--val-tail", type=float, default=0.15)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--hard-thr", type=float, default=0.3)
    ap.add_argument("--hard-per-frame", type=int, default=4)
    ap.add_argument("--easy-per-frame", type=int, default=1)
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_tumhava"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "tum_hava.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "crops"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default="yerel", help="manifest'teki kaynak adı (yerel: oda kayıtları)")
    ap.add_argument("--hard-label", default="background", choices=["background", "bird"])
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    det = Detector(cfg, args.run, "opencv", "cpu", 4, 0.5, 0.5, None)  # hareket koşulu yok: tüm adaylar
    rng = random.Random(args.seed)
    out = Path(args.out)
    manifest = out / "manifest.csv"
    backup = out / f"manifest_{args.source}siz.csv"
    if not backup.exists():  # ilk çalıştırmada bu kaynak eklenmemiş manifest'i sakla
        shutil.copy(manifest, backup)
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] != args.source]  # bu kaynağın önceki kayıtlarını at

    for old in out.glob(f"*/*/{args.source}_*.png"):
        old.unlink()

    fps_gap = 50  # ~2 sn: eğitim ve doğrulama kareleri birbirine çok benzemesin
    for v in args.train:
        if args.val:
            plan = lambda i, n: "train"  # noqa: E731
        else:
            plan = lambda i, n: ("train" if i < n * (1 - args.val_tail) - fps_gap  # noqa: E731
                                 else "val" if i >= n * (1 - args.val_tail) else None)
        r, st = mine(det, v, plan, args, rng, out, cfg["crop"])
        rows += r
        print(f"{v}: {st}")
    for v in args.val:
        r, st = mine(det, v, lambda i, n: "val", args, rng, out, cfg["crop"])
        rows += r
        print(f"{v}: {st}")

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    yer = [r for r in rows if r["source"] == args.source]
    print(f"{args.source} kırpıntı: eğitim {sum(r['split'] == 'train' for r in yer)}, "
          f"doğrulama {sum(r['split'] == 'val' for r in yer)}; manifest {len(rows)} satır")


if __name__ == "__main__":
    main()
