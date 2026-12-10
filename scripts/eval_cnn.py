"""Eğitilmiş CNN'i test bölümünde değerlendir (H3).

Raporlananlar:
  - karışıklık matrisi, sınıf bazında kesinlik / duyarlılık / F1
  - drone sınıfı için boyut grubuna ve arka plan türüne göre duyarlılık
  - model boyutu, CPU ve GPU'da kırpıntı başına çıkarım süresi
  - en emin yanlışlardan örnek ızgarası (hata analizi)

Örnek:
  python scripts/eval_cnn.py --run runs/cnn2
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.data import CropDataset, eval_transform  # noqa: E402
from drone.model import DroneNet, model_size_mb  # noqa: E402


def load_model(run_dir, device):
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    mcfg = ck["cfg"]["model"]
    m = DroneNet(len(ck["classes"]), tuple(mcfg["widths"]), mcfg["dropout"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck["classes"], ck.get("epoch")


@torch.no_grad()
def predict(model, ds, device, bs=512):
    probs = []
    for i in range(0, len(ds), bs):
        x = torch.stack([ds[j][0] for j in range(i, min(i + bs, len(ds)))]).to(device)
        probs.append(torch.softmax(model(x), 1).cpu())
    return torch.cat(probs).numpy()


@torch.no_grad()
def time_per_crop(model, device, n=2000, bs=20):
    """Gerçek kullanıma benzer ölçüm: kare başına 20 aday, tek seferde bir yığın."""
    x = torch.zeros(bs, 3, 64, 64, device=device)
    for _ in range(10):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n // bs):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n // bs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    run = Path(args.run)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, classes, ep = load_model(run, device)
    ds = CropDataset(args.split, classes, eval_transform())
    probs = predict(model, ds, device)
    pred, y = probs.argmax(1), ds.labels
    K = len(classes)

    lines = [f"# CNN değerlendirmesi: {run.name} (epoch {ep}), bölüm: {args.split}, {len(y)} kırpıntı", ""]
    cm = np.zeros((K, K), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    lines += ["## Karışıklık matrisi (satır = gerçek, sütun = tahmin)", "",
              "| | " + " | ".join(classes) + " |", "|---" * (K + 1) + "|"]
    for i, c in enumerate(classes):
        lines.append(f"| **{c}** | " + " | ".join(str(v) for v in cm[i]) + " |")

    lines += ["", "## Sınıf bazında", "", "| Sınıf | Kesinlik | Duyarlılık | F1 | Adet |", "|---|---|---|---|---|"]
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec, rec = tp / max(cm[:, i].sum(), 1), tp / max(cm[i].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        lines.append(f"| {c} | {prec:.4f} | {rec:.4f} | **{f1:.4f}** | {cm[i].sum()} |")
    lines.append(f"\nDoğruluk: {np.mean(pred == y):.4f}")

    if "drone" in classes:
        di = classes.index("drone")
        meta = ds.meta.assign(hit=(pred == di))
        d = meta[meta["label"] == "drone"]
        lines += ["", "## Drone duyarlılığı: boyut ve arka plana göre", "", "| Grup | Adet | Duyarlılık |", "|---|---|---|"]
        for col in ("size_bin", "background"):
            for g, sub in d.groupby(col):
                lines.append(f"| {col}={g} | {len(sub)} | {sub['hit'].mean():.4f} |")

    if ds.meta["source"].nunique() > 1:
        # veri seti kısayolu kontrolü: aynı gerçek sınıf, farklı kaynak -> tahmin dağılımı
        lines += ["", "## Kaynağa göre tahmin dağılımı (veri seti kısayolu kontrolü)", "",
                  "| Gerçek sınıf | Kaynak | Adet | " + " | ".join(f"→ {c}" for c in classes) + " |",
                  "|---|---|---" + "|---" * K + "|"]
        meta = ds.meta.assign(pred=[classes[p] for p in pred])
        for (lab, src), sub in meta.groupby(["label", "source"]):
            frac = [f"{(sub['pred'] == c).mean():.3f}" for c in classes]
            lines.append(f"| {lab} | {src} | {len(sub)} | " + " | ".join(frac) + " |")

    lines += ["", "## Hız ve boyut", "", f"- Model boyutu: {model_size_mb(model):.2f} MB"]
    lines.append(f"- {device.upper()}: kare başına 20 aday için {1000 * time_per_crop(model, device):.2f} ms")
    if device == "cuda":
        cpu_model = model.to("cpu")
        torch.set_num_threads(4)
        lines.append(f"- CPU (4 iş parçacığı): kare başına 20 aday için {1000 * time_per_crop(cpu_model, 'cpu', n=400):.2f} ms")

    # hata analizi: en emin yanlış tahminler
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-probs[wrong, pred[wrong]])][:48]
    if len(wrong):
        tiles = []
        for i in wrong:
            im = cv2.cvtColor(ds.images[i], cv2.COLOR_RGB2BGR)
            im = cv2.copyMakeBorder(im, 14, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(im, f"{classes[y[i]][:2]}>{classes[pred[i]][:2]} {probs[i, pred[i]]:.2f}", (2, 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 200), 1)
            tiles.append(im)
        while len(tiles) % 12:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)])
        cv2.imwrite(str(run / f"errors_{args.split}.png"), cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        lines.append(f"\nEn emin {len(wrong)} yanlış: errors_{args.split}.png (etiket: gerçek>tahmin olasılık)")

    report = "\n".join(lines)
    (run / f"eval_{args.split}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
