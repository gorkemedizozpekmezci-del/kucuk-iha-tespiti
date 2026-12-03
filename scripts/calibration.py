"""CNN kalibrasyonu: "%90 emin" dediği kırpıntıların gerçekten %90'ı doğru mu? Sıcaklık ölçekleme (Guo vd., 2017).

Kırpıntı test setinde (13.411 kırpıntı) iki model için:
  - doğruluk, NLL (negatif log olabilirlik)
  - ECE (beklenen kalibrasyon hatası, 15 kutu): en yüksek olasılığın (tahmin edilen sınıf) güveni ile doğruluğu
    arasındaki ağırlıklı ortalama fark
  - drone ECE: drone olasılığı ile "gerçekten drone mu" arasındaki fark (tespit eşiği drone olasılığına uygulandığı için)
  - sıcaklık ölçekleme: p = softmax(z / T); T doğrulama setinde NLL'i en küçükleyecek biçimde seçilir, testte denetlenir.
    T sınıf sırasını değiştirmez (doğruluk aynı), yalnız olasılıkların ne kadar "emin" olduğunu düzeltir.
  - izotonik regresyon (drone olasılığı için): doğrulama setinde ham drone olasılığından "gerçekten drone olma oranına"
    tekdüze artan bir eşleme (havuzlama algoritması, PAV). Tek bir T ara değerlerdeki aşırı güveni düzeltemediği için.
Sınır: kırpıntı setindeki sınıf oranları (drone %20, kuş %13, arka plan %66) ile videoda adayların oranı (çoğu arka plan)
farklıdır; kalibrasyon kırpıntı düzeyindedir.

Çıktı: outputs/figures/kalibrasyon.png, models/<model>/calibration.json (T), konsola tablo
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.data import CropDataset, eval_transform  # noqa: E402
from drone.detector import load_checkpoint  # noqa: E402

OUT = ROOT / "outputs" / "figures"
RAW, CAL = "#52514e", "#2a78d6"
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def logits_of(model, ds, device):
    X = torch.stack([ds[i][0] for i in range(len(ds))])
    with torch.no_grad():
        return torch.cat([model(X[i:i + 2048].to(device)).cpu() for i in range(0, len(X), 2048)]).numpy()


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(z, y, T=1.0):
    p = softmax(z, T)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def reliability(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 20:  # az örnekli kutu gürültülü: çizilmez
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(int(m.sum()))
    return xs, ys, ns


def fit_isotonic(x, y):
    """PAV (pool adjacent violators): x'e göre sıralı y'ye tekdüze artan en yakın (kareler toplamı) basamak fonksiyonu.
    Her blok [y toplamı, ağırlık, ilk x, son x]; sonraki bloğun ortalaması küçükse iki blok birleştirilir.
    Dönüş: düğüm noktaları (x, y); uygulama np.interp ile (bloklar arası doğrusal)."""
    o = np.argsort(x, kind="stable")
    blocks = []
    for xi, yi in zip(x[o].astype(float), y[o].astype(float)):
        blocks.append([yi, 1.0, xi, xi])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop()
            a = blocks[-1]
            a[0], a[1], a[3] = a[0] + b[0], a[1] + b[1], b[3]
    kx, ky = [], []
    for sy, w, a, b in blocks:
        kx += [a, b]
        ky += [sy / w, sy / w]
    kx = np.array(kx) + np.arange(len(kx)) * 1e-9  # np.interp için kesin artan düğümler
    return kx, np.array(ky)


def apply_isotonic(p, kx, ky):
    return np.interp(p, kx, ky)


def fit_temperature(z, y):
    ts = np.exp(np.linspace(np.log(0.25), np.log(8), 400))
    return float(ts[int(np.argmin([nll(z, y, t) for t in ts]))])


def metrics(z, y, T, drone_idx):
    p = softmax(z, T)
    pred = p.argmax(1)
    return {"dogruluk": float((pred == y).mean()), "nll": nll(z, y, T),
            "ece": ece(p.max(1), (pred == y).astype(float)),
            "ece_drone": ece(p[:, drone_idx], (y == drone_idx).astype(float))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="models/cnn3mb,models/cnn3mb_tumhava")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    plt.rcParams["font.family"] = "DejaVu Sans"
    runs = args.runs.split(",")
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.4), dpi=200, squeeze=False)
    rows = []
    for ax, run in zip(axes[0], runs):
        model, classes = load_checkpoint(ROOT / run, device)
        di = classes.index("drone")
        va, te = (CropDataset(s, classes, eval_transform()) for s in ("val", "test"))
        zv, zt = logits_of(model, va, device), logits_of(model, te, device)
        T = fit_temperature(zv, va.labels)
        before, after = metrics(zt, te.labels, 1.0, di), metrics(zt, te.labels, T, di)
        kx, ky = fit_isotonic(softmax(zv)[:, di], (va.labels == di).astype(float))
        p_iso = apply_isotonic(softmax(zt)[:, di], kx, ky)
        after["ece_drone_izotonik"] = ece(p_iso, (te.labels == di).astype(float))
        rows.append((Path(run).name, T, before, after))
        (ROOT / run / "calibration.json").write_text(json.dumps(
            {"temperature": round(T, 4), "fit": "val NLL",
             "drone_isotonic": {"x": [round(float(v), 5) for v in kx], "y": [round(float(v), 5) for v in ky]},
             "test_before": before, "test_after": after}, ensure_ascii=False, indent=1), encoding="utf-8")
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.2, zorder=0)
        for p, col, ls, name in ((softmax(zt)[:, di], RAW, "--", "ham"), (p_iso, CAL, "-", "izotonik kalibre")):
            xs, ys, _ = reliability(p, (te.labels == di).astype(float))
            e = ece(p, (te.labels == di).astype(float))
            ax.plot(xs, ys, ls, color=col, linewidth=2, marker="o", markersize=4.5, label=f"{name}, ECE {e:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("CNN'in drone olasılığı", color=MUTED, fontsize=9)
        ax.set_ylabel("Gerçekten drone olanların oranı", color=MUTED, fontsize=9)
        ax.set_title(Path(run).name, color=TEXT, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Kalibrasyon: kırpıntı test seti (13.411); köşegen = tam kalibre", color=TEXT, fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "kalibrasyon.png", facecolor="white")
    print("| Model | T | Doğruluk | NLL ham → T | ECE ham → T | Drone ECE ham → T → izotonik |")
    print("|---|---|---|---|---|---|")
    for name, T, b, a in rows:
        print(f"| {name} | {T:.2f} | {b['dogruluk']:.3f} | {b['nll']:.3f} → {a['nll']:.3f} | "
              f"{b['ece']:.3f} → {a['ece']:.3f} | {b['ece_drone']:.3f} → {a['ece_drone']:.3f} → "
              f"{a['ece_drone_izotonik']:.3f} |")


if __name__ == "__main__":
    main()
