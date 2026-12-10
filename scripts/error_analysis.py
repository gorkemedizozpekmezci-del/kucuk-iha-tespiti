"""Hata türleri çözümlemesi ve örnek kareler (H5).

1. DUT test (tek görüntü): kaçırılan her drone için neden ayrılır:
     - "aday yok"      : hiçbir aday kutusu drone'a eşleşmiyor (klasik aşamanın hatası)
     - "CNN reddetti"  : bir aday eşleşiyor ama CNN drone olasılığı < eşik (sınıflandırıcının hatası)
   Boyut ve arka plan (sade / karmaşık) kırılımıyla sayılır; yanlış alarmlar da toplanır.
2. FBD test videoları: kuşa verilen drone tespitleri (zamansal doğrulama öncesi) örneklenir.
3. Örnek galerisi: her satır bir hata türü, her karede drone / kuşun çevresi büyütülmüş.
     yeşil: yer gerçeği, gri: aday, mavi: CNN'in kuş dediği aday, kırmızı: drone tespiti

Çıktı: outputs/figures/hata_ornekleri.png, outputs/figures/hata_cozumlemesi.md
"""
import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.datasets import dut_detection, fbd_frames  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.evaluate import background_clutter, background_tag, is_hit, size_bin  # noqa: E402

OUT = ROOT / "outputs" / "figures"
TILE = 200


def crop_view(frame, focus, cands, probs, dets, gts, bird_idx, others=()):
    """Odak kutusunun çevresini kare olarak kes, kutuları çiz, TILE x TILE döndür."""
    x, y, w, h = focus
    side = int(max(96, 4 * max(w, h)))
    cx, cy = x + w / 2, y + h / 2
    H, W = frame.shape[:2]
    x0 = int(np.clip(cx - side / 2, 0, max(W - side, 0)))
    y0 = int(np.clip(cy - side / 2, 0, max(H - side, 0)))
    view = frame[y0:y0 + side, x0:x0 + side].copy()
    s = TILE / max(view.shape[:2])
    view = cv2.resize(view, (int(view.shape[1] * s), int(view.shape[0] * s)), interpolation=cv2.INTER_AREA)

    def draw(b, col, t=1):
        bx, by, bw, bh = b
        p0 = (int((bx - x0) * s), int((by - y0) * s))
        p1 = (int((bx + bw - x0) * s), int((by + bh - y0) * s))
        cv2.rectangle(view, p0, p1, col, t, cv2.LINE_AA)

    for b, p in zip(cands, probs):
        draw(b, (255, 160, 0) if bird_idx is not None and int(np.argmax(p)) == bird_idx else (170, 170, 170))
    for g in list(gts) + list(others):
        draw(g, (0, 210, 0), 2)
    for d in dets:
        draw(d.box, (0, 0, 255), 2)
    canvas = np.full((TILE, TILE, 3), 30, np.uint8)
    canvas[:view.shape[0], :view.shape[1]] = view
    return canvas


def font(size):
    for name in ("arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def gallery(rows, path, per_row):
    """rows: [(başlık, [(tile, alt yazı), ...]), ...]"""
    pad, head, cap = 8, 30, 20
    W = pad + per_row * (TILE + pad) + 230
    H = pad + len(rows) * (TILE + cap + pad)
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_title, f_cap = font(16), font(12)
    for r, (title, tiles) in enumerate(rows):
        y = pad + r * (TILE + cap + pad)
        d.multiline_text((pad, y + 6), title, font=f_title, fill=(20, 20, 20), spacing=4)
        for c, (tile, sub) in enumerate(tiles[:per_row]):
            x = 230 + c * (TILE + pad)
            img.paste(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)), (x, y))
            d.text((x, y + TILE + 3), sub, font=f_cap, fill=(80, 80, 80))
    del head
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--per-row", type=int, default=6)
    ap.add_argument("--fbd-videos", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml", encoding="utf-8"))
    det = Detector(cfg, args.run, "opencv", "cpu", 4, 0.5, 0.5)
    bird_idx = det.clf.classes.index("bird") if "bird" in det.clf.classes else None

    # 1) DUT test
    fn, fp, hits = [], [], []
    count = Counter()
    n_images = 0
    for img_path, gts in dut_detection("test"):
        frame = cv2.imread(str(img_path))
        det.reset()
        dets, probs, cands = det(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        n_images += 1
        dboxes = [d.box for d in dets]
        for g in gts:
            sb, tag = size_bin(g), background_tag(background_clutter(gray, g))
            if is_hit(g, dboxes):
                count[("bulundu", sb, tag)] += 1
                hits.append((img_path, g))
                continue
            reason = "CNN reddetti" if is_hit(g, cands) else "aday yok"
            count[(reason, sb, tag)] += 1
            fn.append((img_path, g, reason, sb, tag))
        for d in dets:
            if not is_hit(d.box, gts):
                fp.append((img_path, d.box, d.prob))

    def tiles_for(items, n, caption):
        out = []
        for it in rng.sample(items, min(n, len(items))):
            frame = cv2.imread(str(it[0]))
            det.reset()
            dets, probs, cands = det(frame)
            gts = [it[1]] if len(it) > 3 else []
            out.append((crop_view(frame, it[1], cands, probs, dets, gts, bird_idx), caption(it)))
        return out

    rows = [
        ("Kaçırıldı: aday yok\n(küçük, < 32 px)",
         tiles_for([f for f in fn if f[2] == "aday yok" and f[3] in ("<16", "16-32")], args.per_row,
                   lambda f: f"{f[3]} px, {f[4]}")),
        ("Kaçırıldı: aday yok\n(karmaşık arka plan)",
         tiles_for([f for f in fn if f[2] == "aday yok" and f[4] == "karmaşık" and f[3] not in ("<16", "16-32")],
                   args.per_row, lambda f: f"{f[3]} px")),
        ("Kaçırıldı: CNN reddetti\n(aday vardı)",
         tiles_for([f for f in fn if f[2] == "CNN reddetti"], args.per_row, lambda f: f"{f[3]} px, {f[4]}")),
        ("Yanlış alarm\n(DUT test, drone yok)",
         tiles_for(sorted(fp, key=lambda t: -t[2])[:200], args.per_row, lambda f: f"drone olasılığı {f[2]:.2f}")),
    ]

    # 2) FBD: kuşa verilen drone tespitleri
    with open(ROOT / "data" / "crops" / "manifest.csv", newline="", encoding="utf-8") as f:
        videos = sorted({r["image"].rsplit("_", 1)[0] for r in csv.DictReader(f)
                         if r["source"] == "fbd" and r["split"] == "test"})
    bird_tiles = []
    for v in rng.sample(videos, min(args.fbd_videos, len(videos))):
        det.reset()
        for i, frame, birds in fbd_frames(v, "val"):
            dets, probs, cands = det(frame)
            hit = [d for d in dets if is_hit(d.box, birds)]
            if hit:
                b = next(b for b in birds if is_hit(b, [hit[0].box]))
                bird_tiles.append((crop_view(frame, b, cands, probs, dets, [], bird_idx, others=[b]),
                                   f"{v}, kare {i}, p={hit[0].prob:.2f}"))
                break
        if len(bird_tiles) >= args.per_row:
            break
    rows.append(("Yanlış alarm: kuşa drone\n(FBD, zamansal filtre öncesi)", bird_tiles))
    gallery(rows, OUT / "hata_ornekleri.png", args.per_row)

    # 3) sayılar
    lines = ["# Hata çözümlemesi (DUT test, bizim sistem: cnn3mb, eşik 0,5, birleştirme 0,5)", "",
             "| Boyut | Arka plan | Adet | Bulundu | Kaçırıldı: aday yok | Kaçırıldı: CNN reddetti |", "|---|---|---|---|---|---|"]
    keys = sorted({(k[1], k[2]) for k in count}, key=lambda t: (["<16", "16-32", "32-64", ">=64"].index(t[0]), t[1]))
    tot = Counter()
    for sb, tag in keys:
        c = {r: count[(r, sb, tag)] for r in ("bulundu", "aday yok", "CNN reddetti")}
        n = sum(c.values())
        for r in c:
            tot[r] += c[r]
        lines.append(f"| {sb} | {tag} | {n} | {c['bulundu'] / n:.3f} | {c['aday yok'] / n:.3f} | {c['CNN reddetti'] / n:.3f} |")
    n = sum(tot.values())
    lines.append(f"| toplam | | {n} | {tot['bulundu'] / n:.3f} | {tot['aday yok'] / n:.3f} | {tot['CNN reddetti'] / n:.3f} |")
    lines += ["", f"Yanlış alarm: {len(fp)} (görüntü başına {len(fp) / n_images:.3f})"]
    (OUT / "hata_cozumlemesi.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
