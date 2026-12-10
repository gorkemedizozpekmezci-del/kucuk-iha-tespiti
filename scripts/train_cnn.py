"""Hafif CNN'i kırpıntı veri seti üzerinde eğit (H3).

- Eğitim: train bölümü, veri artırma ile
- Model seçimi ve erken durdurma: val bölümü (test'e dokunulmaz)
- Çıktı: runs/<ad>/best.pt, history.csv, curves.png

Örnek:
  python scripts/train_cnn.py --name cnn2
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.data import CropDataset, eval_transform, train_transform  # noqa: E402
from drone.model import DroneNet, count_params, model_size_mb  # noqa: E402


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Bir epoch eğit (optimizer verilirse) ya da değerlendir. (kayıp, doğruluk, makro-F1) döndürür."""
    train = optimizer is not None
    model.train(train)
    total, n, preds, ys = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
            preds.append(out.argmax(1).cpu())
            ys.append(y.cpu())
    p, t = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    f1s = []
    for c in np.unique(t):
        tp = np.sum((p == c) & (t == c))
        prec = tp / max(np.sum(p == c), 1)
        rec = tp / max(np.sum(t == c), 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
    return total / n, float(np.mean(p == t)), float(np.mean(f1s))


def plot_history(hist, path):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="eğitim")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="doğrulama")
    best = min(hist, key=lambda h: h["val_loss"])
    ax[0].axvline(best["epoch"], ls="--", c="gray", label=f"en iyi (epoch {best['epoch']})")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("kayıp"); ax[0].legend(); ax[0].set_title("Kayıp")
    ax[1].plot(ep, [h["train_f1"] for h in hist], label="eğitim")
    ax[1].plot(ep, [h["val_f1"] for h in hist], label="doğrulama")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("makro F1"); ax[1].legend(); ax[1].set_title("Makro F1")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "cnn.yaml"))
    ap.add_argument("--name", default="cnn")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    tcfg = cfg["train"]
    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out / "config.yaml", "w", encoding="utf-8"), allow_unicode=True)

    classes = cfg["classes"]
    t0 = time.time()
    ds_tr = CropDataset("train", classes, train_transform(downscale=tcfg.get("downscale_aug", False)),
                        weather_p=tcfg.get("weather_p", 0.0), seed=tcfg["seed"],
                        exclude_sources=tcfg.get("exclude_sources", ()))
    ds_va = CropDataset("val", classes, eval_transform(), exclude_sources=tcfg.get("exclude_sources", ()))
    print(f"veri yüklendi ({time.time() - t0:.0f} sn) | train {dict(zip(classes, ds_tr.class_counts()))} "
          f"| val {dict(zip(classes, ds_va.class_counts()))}")

    kw = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], pin_memory=device == "cuda")
    if tcfg.get("sampler") == "source_balanced":
        # her (kaynak, sınıf) grubu eşit sıklıkta; epoch boyu veri seti boyu kadar, iadeli örnekleme
        sw = tcfg.get("source_weights") or {}
        w = torch.as_tensor(ds_tr.source_balanced_weights(sw))
        sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(ds_tr), replacement=True)
        dl_tr = DataLoader(ds_tr, sampler=sampler, drop_last=True, **kw)
        print("örnekleme: kaynak dengeli (her kaynak-sınıf grubu eşit sıklıkta)"
              + (f", kaynak çarpanları {sw}" if sw else ""))
    else:
        dl_tr = DataLoader(ds_tr, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(ds_va, shuffle=False, **kw)

    model = DroneNet(len(classes), tuple(cfg["model"]["widths"]), cfg["model"]["dropout"]).to(device)
    print(f"model: {count_params(model):,} parametre, {model_size_mb(model):.2f} MB, cihaz: {device}")
    if tcfg.get("init_from"):  # ince ayar: önceden eğitilmiş modelden başla
        ck = torch.load(ROOT / tcfg["init_from"] / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"başlangıç ağırlıkları: {tcfg['init_from']}")

    weight = None
    if tcfg.get("class_weights") == "balanced" and tcfg.get("sampler") != "source_balanced":
        cnt = ds_tr.class_counts().astype(np.float32)
        weight = torch.tensor(cnt.sum() / (len(cnt) * cnt), device=device)
        print("sınıf ağırlıkları:", dict(zip(classes, weight.cpu().numpy().round(2))))
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    hist, best_loss, bad = [], float("inf"), 0
    for ep in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        tr = run_epoch(model, dl_tr, loss_fn, device, optimizer)
        va = run_epoch(model, dl_va, loss_fn, device)
        scheduler.step()
        h = dict(epoch=ep, train_loss=tr[0], train_acc=tr[1], train_f1=tr[2],
                 val_loss=va[0], val_acc=va[1], val_f1=va[2], lr=optimizer.param_groups[0]["lr"])
        hist.append(h)
        mark = ""
        if va[0] < best_loss:
            best_loss, bad, mark = va[0], 0, " *"
            torch.save({"model": model.state_dict(), "classes": classes, "cfg": cfg, "epoch": ep}, out / "best.pt")
        else:
            bad += 1
        print(f"epoch {ep:2d} | eğitim kayıp {tr[0]:.4f} F1 {tr[2]:.4f} | doğrulama kayıp {va[0]:.4f} "
              f"F1 {va[2]:.4f} | {time.time() - t0:.0f} sn{mark}", flush=True)
        if bad >= tcfg["early_stop_patience"]:
            print(f"erken durdurma: {tcfg['early_stop_patience']} epoch boyunca doğrulama kaybı iyileşmedi")
            break

    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    plot_history(hist, out / "curves.png")
    best = min(hist, key=lambda h: h["val_loss"])
    print(f"en iyi epoch {best['epoch']}: doğrulama kayıp {best['val_loss']:.4f}, makro F1 {best['val_f1']:.4f}")
    print(f"kaydedildi: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
