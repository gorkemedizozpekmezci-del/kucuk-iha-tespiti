"""Aşama aşama görselleştirme: tek bir karede tespit hattının her adımı ve ilgili ders (rapor / sunum figürü).

12 aşama (3 satır x 4 sütun). Her karede drone'un çevresi sağ üstte büyütülür (yeşil çerçeve = yer gerçeği):
  1 giriş   2 gri ton   3 kontrast germe   4 Gauss
  5 Sobel   6 kenar yoğunluğu (log)   7 gökyüzü maskesi (Otsu + morfoloji)   8 black-hat / top-hat
  9 kare farkı   10 sigma eşikleme   11 açma / kapama + bağlı bileşenler   12 adaylar + CNN kararı

Örnek:
  python scripts/make_pipeline_figure.py --video video19 --frame 60
Çıktı: outputs/figures/asamalar.png (ve docs/figures/ kopyası elle alınır)
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.candidates import binarize, clean_mask, motion_response, tophat_response  # noqa: E402
from drone.datasets import dut_tracking  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.preprocess import contrast_stretch, resize_keep_aspect, to_gray  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402

OUT = ROOT / "outputs" / "figures"
TEXT, MUTED = "#0b0b0b", "#52514e"


def to_rgb(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_resp(resp, pct=99.7):
    """Seyrek yanıt haritalarını görünür kıl: yüksek yüzdelikte kırp, 0-255'e ölçekle."""
    r = resp.astype(np.float32)
    hi = max(float(np.percentile(r, pct)), 1.0)
    return np.clip(r / hi * 255, 0, 255).astype(np.uint8)


def with_inset(img_rgb, box, zoom=4, size=0.42):
    """Kutunun çevresini büyütüp sağ üst köşeye yerleştir; kutuyu ve büyütme bölgesini çiz."""
    out = img_rgb.copy()
    H, W = out.shape[:2]
    x, y, w, h = (int(v) for v in box)
    cx, cy = x + w // 2, y + h // 2
    side = int(max(40, 3.0 * max(w, h)))
    x0, y0 = int(np.clip(cx - side // 2, 0, W - side)), int(np.clip(cy - side // 2, 0, H - side))
    crop = out[y0:y0 + side, x0:x0 + side].copy()
    cv2.rectangle(crop, (x - x0, y - y0), (x - x0 + w, y - y0 + h), (40, 200, 60), 1)
    S = int(size * H)
    big = cv2.resize(crop, (S, S), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(out, (x0, y0), (x0 + side, y0 + side), (255, 210, 0), 2)
    out[4:4 + S, W - S - 4:W - 4] = big
    cv2.rectangle(out, (W - S - 5, 3), (W - 4, 4 + S), (255, 210, 0), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="video19")
    ap.add_argument("--frame", type=int, default=60)
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    pcfg, tcfg, scfg = cfg["preprocess"], cfg["tophat"], cfg["sky"]

    items = list(dut_tracking(args.video))
    det = Detector(cfg, args.run, "opencv", "cpu", 4, 0.5, 0.5, 0.75)
    tf = TemporalFilter(5, 3)
    for p, _ in items[max(0, args.frame - 6):args.frame]:  # zamansal doğrulama ve kare farkı için önceki kareler
        dets, _, _ = det(cv2.imread(str(p)))
        tf([(d.box, d.prob) for d in dets])
    prev = det.gen.prev_gray
    path, gts = items[args.frame]
    frame = cv2.imread(str(path))
    dets, probs, cands = det(frame)
    conf = {tuple(b) for b, _ in tf([(d.box, d.prob) for d in dets])}
    gt = gts[0]

    # ara adımlar (çalışma çözünürlüğünde, aday üreticiyle aynı işlemler)
    small, scale = resize_keep_aspect(frame, pcfg["resize_width"])
    g_box = tuple(v * scale for v in gt)  # orijinal -> çalışma çözünürlüğü
    gray0 = to_gray(small)
    stretched = contrast_stretch(gray0, pcfg["stretch_low_pct"], pcfg["stretch_high_pct"])
    blurred = cv2.GaussianBlur(stretched, (pcfg["blur_ksize"],) * 2, 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    dens = np.log1p(cv2.blur(mag, (scfg["density_ksize"],) * 2))
    sky = det.gen.debug["sky"]
    resp = tophat_response(blurred, tcfg["se_size"], tcfg["polarity"])
    motion = motion_response(prev, blurred) if prev is not None else np.zeros_like(blurred)
    binary = binarize(resp, tcfg["threshold"], tcfg["sigma_k"], tcfg["fixed_value"], stats_mask=sky)
    mbin = binarize(motion, cfg["motion"]["threshold"], cfg["motion"]["sigma_k"], cfg["motion"]["fixed_value"],
                    stats_mask=sky)
    both = cv2.bitwise_or(binary, mbin)
    cleaned = clean_mask(both, cfg["morphology"]["open_ksize"], cfg["morphology"]["close_ksize"])
    n, labels = cv2.connectedComponents(cleaned)
    rng = np.random.default_rng(0)
    colors = np.vstack([[0, 0, 0], rng.integers(60, 255, (max(n - 1, 1), 3))]).astype(np.uint8)
    comp = colors[labels]

    # 12. aşama: tam çözünürlükte adaylar ve CNN kararları
    final = frame.copy()
    bird_idx = det.clf.classes.index("bird") if "bird" in det.clf.classes else None
    lw = max(1, round(frame.shape[1] / 900))
    for b, pr in zip(cands, probs):
        x, y, w, h = (int(v) for v in b)
        is_bird = bird_idx is not None and int(np.argmax(pr)) == bird_idx
        cv2.rectangle(final, (x, y), (x + w, y + h), (255, 160, 0) if is_bird else (170, 170, 170), lw)
    for d in dets:
        x, y, w, h = (int(v) for v in d.box)
        col = (0, 0, 255) if tuple(d.box) in conf else (0, 220, 255)
        cv2.rectangle(final, (x, y), (x + w, y + h), col, 3 * lw)
    final_s = cv2.resize(final, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)

    tiles = [
        (to_rgb(small), "1. Giriş karesi", "video, 960 px çalışma genişliği"),
        (to_rgb(gray0), "2. Gri ton", "Ders 2, 4"),
        (to_rgb(stretched), "3. Yüzdelik kontrast germe", "histogram, CDF, LUT · Ders 5–6"),
        (to_rgb(blurred), "4. Gauss filtresi (3×3)", "Ders 7–8"),
        (to_rgb(show_resp(mag, 99)), "5. Sobel gradyan büyüklüğü", "Ders 9"),
        (to_rgb(cv2.normalize(dens, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)),
         "6. Kenar yoğunluğu + log", "ortalama filtre, log dönüşümü · Ders 5, 7"),
        (to_rgb(sky), "7. Gökyüzü maskesi", "Otsu + açma / kapama · Ders 10–11"),
        (to_rgb(show_resp(resp)), "8. Black-hat / top-hat yanıtı", "SE 15, 3 seviyeli piramit · Ders 11–12"),
        (to_rgb(show_resp(motion)), "9. Ardışık kare farkı", "hareket kaynağı"),
        (to_rgb(both), "10. Sigma eşikleme", "eşik = ort. + 5σ (gökyüzünden) · Ders 10"),
        (comp, "11. Açma / kapama + bağlı bileşenler", f"{n - 1} bileşen · Ders 11"),
        (to_rgb(final_s), "12. Adaylar + hafif CNN",
         f"{len(cands)} aday (gri) → kırmızı: onaylı drone"
         + (f", olasılık {max(d.prob for d in dets):.2f}" if dets else "")),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(16, 9.4), dpi=170)
    plt.rcParams["font.family"] = "DejaVu Sans"
    for ax, (img, title, sub) in zip(axes.ravel(), tiles):
        ax.imshow(with_inset(img, g_box))
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left", pad=16)
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
        ax.axis("off")
    fig.suptitle(f"Tespit hattı aşama aşama (DUT {args.video}, kare {args.frame}); sağ üstte drone çevresi büyütülmüş",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "asamalar.png", facecolor="white")
    print(OUT / "asamalar.png")


if __name__ == "__main__":
    main()
