"""Demo videolarını başlık kartlarıyla tek bir videoda birleştir (H5).

Önce scripts/demo.py ile klipler üretilir (outputs/demo/*.mp4), sonra bu betik:
  - her klibin önüne Türkçe başlık kartı ekler (Pillow ile, sistem yazı tipi),
  - açılış ve kapanış kartı ekler,
  - ffmpeg ile H.264 (yaygın oynatıcılar ve sunum programlarıyla uyumlu) tek dosya yazar.

Gerekli: PATH'te ffmpeg.
Çıktı: outputs/demo/demo.mp4
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "outputs" / "demo"
FPS = 25
CARD_SEC = 3

CLIPS = [
    ("dut_video19.mp4", "Sabit kamera, gökyüzünde küçük drone",
     "DUT takip video19 · drone ~43 px · yeşil: yer gerçeği, kırmızı: onaylı tespit"),
    ("dut_video05.mp4", "Hareketli kamera",
     "DUT takip video05 · kamera dönerken kare farkı her yerde büyür"),
    ("dut_video13.mp4", "Sınır durumu: bina önünde drone",
     "DUT takip video13 · karmaşık arka plan: bu klipte drone hiç onaylanmıyor (bilinen sınır)"),
    ("fbd_bird_136.mp4", "Kuş videosu (drone yok)",
     "FBD-SV-2024 · mavi: CNN'in kuş dediği adaylar · her drone tespiti yanlış alarmdır"),
]


def font(size, bold=False):
    for name in (("arialbd.ttf", "segoeuib.ttf") if bold else ("arial.ttf", "segoeui.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def card(size, title, lines):
    W, H = size
    img = Image.new("RGB", (W, H), (18, 18, 20))
    d = ImageDraw.Draw(img)
    d.text((60, H // 2 - 60), title, font=font(40, True), fill=(240, 240, 240))
    for i, ln in enumerate(lines):
        d.text((60, H // 2 + 6 + 32 * i), ln, font=font(22), fill=(190, 190, 190))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def write_still(path, img, seconds):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (img.shape[1], img.shape[0]))
    for _ in range(int(seconds * FPS)):
        w.write(img)
    w.release()


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg bulunamadı (PATH)")
    clips = [(DEMO / f, t, s) for f, t, s in CLIPS if (DEMO / f).exists()]
    if not clips:
        sys.exit("önce scripts/demo.py ile klipleri üretin")
    cap = cv2.VideoCapture(str(clips[0][0]))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()

    e2e = {t: json.loads((ROOT / "outputs" / "e2e" / f"{t}.json").read_text(encoding="utf-8"))
           for t in ("ours_merge_m075_t35", "yolo_t35")}
    r, y = e2e["ours_merge_m075_t35"], e2e["yolo_t35"]

    def tr(v, d=2):  # Türkçe ondalık ayırıcı
        return f"{v:.{d}f}".replace(".", ",")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts = []
        p = tmp / "00_acilis.mp4"
        write_still(p, card(size, "Gökyüzündeki küçük İHA'ların tespiti", [
            "Klasik aday üretimi (top-hat, gökyüzü maskesi, kare farkı) + hafif CNN (0,59 MB)",
            "gri: aday · mavi: kuş · sarı: drone (onaysız) · kırmızı: onaylı drone · yeşil: yer gerçeği",
            "Sağ sütun: gökyüzü maskesi, top-hat yanıtı, kare farkı"]), CARD_SEC + 1)
        parts.append(p)
        for i, (clip, title, sub) in enumerate(clips, 1):
            p = tmp / f"{i:02d}_kart.mp4"
            write_still(p, card(size, title, [sub]), CARD_SEC)
            parts += [p, clip]
        p = tmp / "99_kapanis.mp4"
        write_still(p, card(size, "Özet (hareket koşulu + zamansal doğrulama)", [
            f"DUT takip videoları: duyarlılık {tr(r['trk']['recall'][-1][2])}, "
            f"kare başına yanlış alarm {tr(r['trk']['fp_per_frame'])}",
            f"FBD kuş videoları: {r['fbd']['alarms_per_min']:.0f} yanlış alarm / dk, "
            f"kuş kaynaklı {tr(r['fbd']['bird_alarms_per_min'], 1)} / dk",
            "CPU (640×480): 48 FPS (4 iş parçacığı), 33 FPS (1 iş parçacığı)",
            f"Karşılaştırma, YOLO11n (aynı veri): duyarlılık {tr(y['trk']['recall'][-1][2])}, "
            f"kare başına {tr(y['trk']['fp_per_frame'])}, FBD {y['fbd']['alarms_per_min']:.0f} / dk, 56 FPS (4 iş p.)"]),
            CARD_SEC + 3)
        parts.append(p)

        lst = tmp / "liste.txt"
        lst.write_text("".join(f"file '{q.as_posix()}'\n" for q in parts), encoding="utf-8")
        out = DEMO / "demo.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-r", str(FPS), str(out)], check=True)
    print(out, f"{out.stat().st_size / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
