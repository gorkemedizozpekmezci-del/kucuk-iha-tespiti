"""Rapor grafikleri (H4/H5): outputs/e2e/*.json sonuçlarından.

Çıktı: outputs/figures/
  recall_boyut.png     DUT test: hedef boyutuna göre drone duyarlılığı, bizim / YOLO11n
  yanlis_alarm.png     video kümelerinde yanlış alarm (küçük çoklu grafik: takip, FBD)
  hiz.png              CPU hızı (640x480), 4 ve 1 iş parçacığı, 15 FPS hedefi
  kotu_hava.png        yapay kötü havada duyarlılık ve yanlış alarm (outputs/weather/*.json), şiddete göre
  kamera.png           düşük kaliteli kamerada duyarlılık: bozulma türü ve şiddete göre, bizim / YOLO11n / melez
  kamera_ornek.png     kamera bozulmalarının bir drone üzerindeki görünümü (DUT video13; veri seti yoksa atlanır)

Hız değerleri bench_pipeline.py / bench_yolo.py çıktılarından (deney notlarındaki tablo) elle girilmiştir.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E2E = ROOT / "outputs" / "e2e"
OUT = ROOT / "outputs" / "figures"

# renkler: kategorik paletin ilk üç yuvası (doğrulanmış), metin ve ızgara nötr
OURS, YOLO, HYBRID = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"

SPEED = {  # FPS, 640x480, docs/deney_notlari.md "H4: YOLO11n ile karşılaştırma"
    "4 iş parçacığı": {"Bizim (aday + CNN)": 48.2, "YOLO11n (ONNX Runtime)": 56.1},
    "1 iş parçacığı": {"Bizim (aday + CNN)": 33.2, "YOLO11n (ONNX Runtime)": 20.0},
}


def load(tag):
    return json.loads((E2E / f"{tag}.json").read_text(encoding="utf-8"))


def style(ax, ylabel):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=MUTED)


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEXT)


def recall_by_size():
    ours, yolo = load("ours_merge")["dut"]["recall"], load("yolo")["dut"]["recall"]
    names = [r[0] for r in ours]
    counts = [r[1] for r in ours]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    b1 = ax.bar(x - w / 2 - 0.01, [r[2] for r in ours], w, color=OURS, label="Bizim (aday + CNN)")
    b2 = ax.bar(x + w / 2 + 0.01, [r[2] for r in yolo], w, color=YOLO, label="YOLO11n")
    bar_labels(ax, list(b1) + list(b2), lambda v: f"{v:.2f}")
    ax.set_xticks(x, [f"{n} px\n({c} drone)" if n != "toplam" else f"toplam\n({c})" for n, c in zip(names, counts)],
                  color=TEXT, fontsize=8)
    ax.set_ylim(0, 1.08)
    style(ax, "Drone duyarlılığı (gevşek eşleşme)")
    ax.set_title("DUT test: hedef boyutuna göre duyarlılık", color=TEXT, fontsize=10, loc="left", pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "recall_boyut.png", facecolor=SURFACE)
    plt.close(fig)


def false_alarms():
    rows = [("Birleştirme", "ours_merge", OURS), ("+ zamansal 3/5", "ours_merge_t35", OURS),
            ("+ hareket + zamansal", "ours_merge_m075_t35", OURS), ("YOLO11n + zamansal", "yolo_t35", YOLO)]
    data = [(name, load(tag), col) for name, tag, col in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), dpi=200)
    panels = [("DUT takip videoları: kare başına yanlış alarm", lambda r: r["trk"]["fp_per_frame"], lambda v: f"{v:.2f}"),
              ("FBD kuş videoları (drone yok): yanlış alarm / dk", lambda r: r["fbd"]["alarms_per_min"], lambda v: f"{v:.0f}")]
    for ax, (title, get, fmt) in zip(axes, panels):
        vals = [get(r) for _, r, _ in data]
        bars = ax.bar(range(len(vals)), vals, 0.7, color=[c for *_, c in data])
        bar_labels(ax, bars, fmt)
        ax.set_xticks(range(len(vals)), [n.replace(" + ", "\n+ ") for n, *_ in data], fontsize=7, color=TEXT)
        style(ax, "")
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_title(title, color=TEXT, fontsize=9, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=OURS), plt.Rectangle((0, 0), 1, 1, color=YOLO)]
    fig.legend(handles, ["Bizim sistem", "YOLO11n"], frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "yanlis_alarm.png", facecolor=SURFACE)
    plt.close(fig)


def speed():
    groups = list(SPEED)
    systems = list(SPEED[groups[0]])
    x = np.arange(len(groups))
    w = 0.38
    fig, ax = plt.subplots(figsize=(5.5, 3.4), dpi=200)
    for i, (s, col) in enumerate(zip(systems, (OURS, YOLO))):
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), [SPEED[g][s] for g in groups], w, color=col, label=s)
        bar_labels(ax, bars, lambda v: f"{v:.0f}")
    ax.axhline(15, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("hedef: 15 FPS", (0.5, 15), xytext=(0, 0), textcoords="offset points",
                ha="center", va="center", fontsize=8, color=MUTED, bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none"))
    ax.set_xticks(x, groups, color=TEXT, fontsize=9)
    ax.set_ylim(0, 65)
    style(ax, "FPS (CPU, 640×480)")
    ax.set_title("Uçtan uca CPU hızı", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "hiz.png", facecolor=SURFACE)
    plt.close(fig)


WEATHER = [("ours_baseline", "Bizim, başlangıç (cnn3mb)", MUTED, "--"),
           ("ours_nihai_v4", "Bizim, nihai (tüm hava CNN + uyarlama, configs/tum_hava.yaml)", OURS, "-"),
           ("yolo", "YOLO11n (temiz veriyle)", YOLO, "--"),
           ("yolo_hava", "YOLO11n (kötü hava eğitimli)", YOLO, "-")]


def weather():
    """2 x 4 küçük çoklu grafik: üst satır duyarlılık, alt satır kare başına yanlış alarm; sütunlar hava türü."""
    wdir = ROOT / "outputs" / "weather"
    runs = [(json.loads((wdir / f"{t}.json").read_text(encoding="utf-8"))["sonuc"], n, c, ls)
            for t, n, c, ls in WEATHER if (wdir / f"{t}.json").exists()]
    if not runs:
        return
    kinds = [("sis", "Sis"), ("gece", "Gece / düşük ışık"), ("yagmur", "Yağmur"), ("kar", "Kar")]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), dpi=200, sharex=True)
    for j, (k, title) in enumerate(kinds):
        for res, name, col, ls in runs:
            clean = next(r for r in res if r["kosul"] == "temiz")
            rows = [clean] + sorted((r for r in res if r["kosul"] == k), key=lambda r: r["siddet"])
            x = [r["siddet"] for r in rows]
            for i, key in enumerate(("duyarlilik", "yanlis_alarm_kare")):
                axes[i, j].plot(x, [r[key] for r in rows], ls, color=col, linewidth=2, marker="o", markersize=5,
                                label=name)
        axes[0, j].set_title(title, color=TEXT, fontsize=10, loc="left")
        axes[0, j].set_ylim(0, 1)
        axes[1, j].set_ylim(0, 0.6)
        axes[1, j].set_xticks([0, 1, 2, 3], ["temiz", "hafif", "orta", "yoğun"], fontsize=8, color=TEXT)
        for i in range(2):
            style(axes[i, j], ("Duyarlılık" if i == 0 else "Yanlış alarm / kare") if j == 0 else "")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.suptitle("Yapay kötü havada DUT takip videoları (6 video, 1100 kare)", color=TEXT, fontsize=10, x=0.01,
                 ha="left", y=0.985)
    fig.legend(h, lab, frameon=False, fontsize=8, loc="upper left", ncol=2, bbox_to_anchor=(0.005, 0.955), handlelength=4)
    fig.savefig(OUT / "kotu_hava.png", facecolor=SURFACE)
    plt.close(fig)


CAMERA = [("kamera_ours", "Bizim (tüm hava CNN, configs/tum_hava.yaml)", OURS, "-", "o"),
          ("kamera_yolo_hava", "YOLO11n (kötü hava eğitimli)", YOLO, "--", "s"),
          ("kamera_hybrid09", "Melez (bizim + YOLO11n, 0,9)", HYBRID, "-", "^")]


def camera():
    """1 x 6 küçük çoklu grafik: beş bozulma türünde şiddete göre duyarlılık + iki kamera profili."""
    wdir = ROOT / "outputs" / "weather"
    runs = [(json.loads((wdir / f"{t}.json").read_text(encoding="utf-8"))["sonuc"], n, c, ls, mk)
            for t, n, c, ls, mk in CAMERA if (wdir / f"{t}.json").exists()]
    if not runs:
        return
    kinds = [("jpeg", "JPEG sıkıştırma", ["temiz", "q40", "q20", "q10"]),
             ("cozunurluk", "Düşük çözünürlük", ["temiz", "480p", "360p", "240p"]),
             ("bulaniklik", "Hareket bulanıklığı", ["temiz", "7 px", "13 px", "21 px"]),
             ("gurultu", "Algılayıcı gürültüsü", ["temiz", "σ 4", "σ 8", "σ 14"]),
             ("fps", "Düşük kare hızı", ["25", "12,5", "8,3", "5"])]
    fig, axes = plt.subplots(1, 6, figsize=(13, 3.3), dpi=200, gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1, 1.6]))
    for j, (k, title, ticks) in enumerate(kinds):
        ax = axes[j]
        for res, name, col, ls, mk in runs:
            clean = next(r for r in res if r["kosul"] == "temiz")
            rows = [clean] + sorted((r for r in res if r["kosul"] == k), key=lambda r: r["siddet"])
            ax.plot([r["siddet"] for r in rows], [r["duyarlilik"] for r in rows], ls, color=col, linewidth=2,
                    marker=mk, markersize=5, label=name)
        ax.set_title(title, color=TEXT, fontsize=9, loc="left")
        ax.set_ylim(0.5, 1)
        ax.set_xticks([0, 1, 2, 3], ticks, fontsize=7, color=TEXT)
        style(ax, "Duyarlılık" if j == 0 else "")
    ax = axes[5]
    profs = [("temiz", "temiz"), ("web_kamerasi", "web\nkamerası"), ("guvenlik_kamerasi", "güvenlik\nkamerası")]
    w = 0.26
    for i, (res, name, col, ls, mk) in enumerate(runs):
        vals = [next(r for r in res if r["kosul"] == p)["duyarlilik"] for p, _ in profs]
        bars = ax.bar(np.arange(3) + (i - 1) * (w + 0.02), vals, w, color=col)
        bar_labels(ax, bars, lambda v: f"{v:.2f}".replace(".", ","))
    ax.set_xticks(range(3), [t for _, t in profs], fontsize=7, color=TEXT)
    ax.set_ylim(0.5, 1)
    ax.set_title("Kamera profilleri", color=TEXT, fontsize=9, loc="left")
    style(ax, "")
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.suptitle("Düşük kaliteli kamera benzetimi, DUT takip videoları (6 video, 1100 kare)", color=TEXT, fontsize=10,
                 x=0.01, ha="left", y=0.98)
    fig.legend(h, lab, frameon=False, fontsize=8, loc="upper left", ncol=3, bbox_to_anchor=(0.005, 0.92),
               handlelength=4)
    fig.savefig(OUT / "kamera.png", facecolor=SURFACE)
    plt.close(fig)


def camera_examples(video="video13", frame_no=100, win=(192, 120)):
    """Aynı karenin bozulmuş halleri, drone çevresinden büyütülmüş kesit (en yakın komşu, pikseller görünsün)."""
    import cv2
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from drone.camera import CameraSim
    from drone.datasets import dut_tracking
    try:
        path, gts = next(it for i, it in enumerate(dut_tracking(video)) if i == frame_no)
    except (StopIteration, FileNotFoundError, OSError):
        return
    frame = cv2.imread(str(path))
    H, W = frame.shape[:2]
    x, y, bw, bh = gts[0]
    cx, cy = x + bw // 2, y + bh // 2
    x0 = int(np.clip(cx - win[0] // 2, 0, W - win[0]))
    y0 = int(np.clip(cy - win[1] // 2, 0, H - win[1]))
    panels = [("Temiz (1920×1080)", None), ("JPEG kalite 10", ("jpeg", 3)), ("240p", ("cozunurluk", 3)),
              ("Hareket bulanıklığı 21 px", ("bulaniklik", 3)), ("Gürültü σ 14", ("gurultu", 3)),
              ("Web kamerası profili", ("web_kamerasi", 0)), ("Güvenlik kamerası profili", ("guvenlik_kamerasi", 0))]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 1.9), dpi=200)
    for ax, (title, sim) in zip(axes, panels):
        img = frame if sim is None else CameraSim(sim[0], sim[1], seed=0)(frame, restore=True)
        crop = img[y0:y0 + win[1], x0:x0 + win[0]]
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), interpolation="nearest")
        ax.set_title(title, color=TEXT, fontsize=8, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "kamera_ornek.png", facecolor=SURFACE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    recall_by_size()
    false_alarms()
    speed()
    weather()
    camera()
    camera_examples()
    print("\n".join(str(p) for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
