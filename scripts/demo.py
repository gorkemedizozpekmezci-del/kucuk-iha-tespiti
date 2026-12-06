"""Demo: bir video üzerinde uçtan uca tespit, açıklamalı çıktı (H5).

Kaynaklar (biri seçilir; hiçbiri verilmezse dosya seçme penceresi açılır):
  --input  video dosyası, görüntü klasörü, tek görüntü ya da ağ akışı (rtsp://, http://: IP / güvenlik kamerası)
  --camera kamera numarası (ör. 0)
  --dut    DUT takip videosu adı (ör. video13); yer gerçeği yeşil çizilir
  --fbd    FBD-SV-2024 test videosu adı; kuş etiketleri mavi çizilir

Çizimler:
  ince gri     : aday bölgeler (klasik aşama)
  ince mavi    : CNN'in kuş dediği adaylar
  sarı         : drone tespiti (henüz onaylanmamış)
  kırmızı      : onaylanmış drone tespiti (hareket koşulu + zamansal doğrulama)
  yeşil        : yer gerçeği (veri seti girişlerinde)
Alttaki şeritte aşama süreleri ve FPS (yalnız tespit hattı; okuma ve çizim hariç).
--panels ile sağda ara çıktılar gösterilir: gökyüzü maskesi, top-hat yanıtı, kare farkı.

Canlı pencere tuşları (--show ya da dosya seçme penceresiyle açıldığında):
  boşluk: duraklat / sürdür    p: ara çıktı panelleri    o: başka dosya aç
  r: baştan oynat              f: tam ekran              q / Esc: çık
Video, kaynağın kendi hızından hızlı oynatılmaz.

Örnekler:
  python scripts/demo.py                                   # dosya seç, canlı izle
  python scripts/demo.py --input video.mp4 --show --panels
  python scripts/demo.py --dut video13 --out outputs/demo/video13.mp4
  python scripts/demo.py --camera 0 --show
  python scripts/demo.py --input "rtsp://kullanici:sifre@192.168.1.10:554/stream1" --show   # IP / güvenlik kamerası
"""
import argparse
import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.candidates import motion_response, tophat_response  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm", ".mpg", ".mpeg"}
WINDOW = "drone demo"
GORUS = {"normal": "normal", "gece": "GECE", "sis": "SIS", "yagis": "YAGMUR/KAR"}


def pick_file(initial_dir=None):
    """Dosya seçme penceresi (tkinter, Python ile gelir). İptal edilirse None."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    pat = " ".join(f"*{e}" for e in sorted(VID_EXT | IMG_EXT))
    path = filedialog.askopenfilename(
        parent=root, title="Video ya da görüntü seçin", initialdir=initial_dir or str(Path.home()),
        filetypes=[("Video / görüntü", pat), ("Tüm dosyalar", "*.*")])
    root.destroy()
    return path or None


LIVE_SCHEMES = {"rtsp", "rtsps", "rtmp", "udp", "rtp", "srt"}


def is_stream(value):
    return isinstance(value, str) and "://" in value


def safe_url(url):
    """Adresi kullanıcı adı / şifre olmadan göster (ör. rtsp://kullanici:sifre@ip/... -> rtsp://ip/...)."""
    u = urlsplit(url)
    host = u.hostname or ""
    return f"{u.scheme}://{host}{':' + str(u.port) if u.port else ''}{u.path}"


class LatestFrame:
    """Canlı kaynakta (kamera, ağ akışı) ayrı iş parçacığıyla okur, yalnız en son kareyi tutar.

    Tespit kameranın kare hızından yavaşsa OpenCV'nin tamponu dolar ve görüntü giderek geride kalır;
    burada eski kareler atlanır, gecikme birikmez.
    """

    def __init__(self, cap):
        self.cap, self.frame, self.ok, self.new = cap, None, True, threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.ok:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, frame
            self.new.set()

    def read(self, timeout=5.0):
        if not self.new.wait(timeout):
            return False, None
        with self.lock:
            self.new.clear()
            return self.ok, self.frame

    def stop(self):
        self.ok = False


class Source:
    """Kareleri (kare, drone kutuları, kuş kutuları) olarak verir; fps = kaynağın oynatma hızı."""

    def __init__(self, args, kind, value):
        self.kind, self.value, self.max_frames = kind, value, args.max_frames
        self.fps = args.fps
        self.cap = None
        self.live = None
        if kind == "input" and is_stream(value):
            kind = self.kind = "stream"
        if kind == "camera":
            self.cap = cv2.VideoCapture(value)
        elif kind == "stream":
            # RTSP'de TCP: kayıp paket yüzünden bozuk kare olmasın (OpenCV FFmpeg arka ucu)
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            self.cap = cv2.VideoCapture(value, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                sys.exit(f"akış açılamadı: {safe_url(value)}")
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if 1 <= fps <= 120:
                self.fps = fps
        elif kind == "input":
            p = Path(value)
            if not p.exists():
                sys.exit(f"dosya bulunamadı: {p}")
            if not (p.is_dir() or p.suffix.lower() in IMG_EXT):
                self.cap = cv2.VideoCapture(str(p))
                if not self.cap.isOpened():
                    sys.exit(f"video açılamadı: {p}")
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                if 1 <= fps <= 120:
                    self.fps = fps
        if kind == "stream":
            self.name = safe_url(value)
        else:
            self.name = Path(str(value)).name if kind == "input" else f"{kind} {value}"
        # canlı kaynakta eski kareleri atla (gecikme birikmesin); HTTP ile açılan video dosyası sırayla okunur
        live = kind == "camera" or (kind == "stream" and urlsplit(value).scheme.lower() in LIVE_SCHEMES)
        if live and self.cap is not None and self.cap.isOpened():
            self.live = LatestFrame(self.cap)

    def __iter__(self):
        for i, item in enumerate(self._frames()):
            if self.max_frames and i >= self.max_frames:
                break
            if item[0] is None:
                continue
            yield item

    def _frames(self):
        if self.kind == "dut":
            from drone.datasets import dut_tracking
            for p, gts in dut_tracking(self.value):
                yield cv2.imread(str(p)), gts, []
            return
        if self.kind == "fbd":
            from drone.datasets import fbd_frames
            for _, frame, birds in fbd_frames(self.value, "val"):
                yield frame, [], birds
            return
        if self.cap is None:  # görüntü ya da görüntü klasörü
            p = Path(self.value)
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
            for f in files:
                yield cv2.imread(str(f)), [], []
            return
        if self.kind == "input":
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, frame = self.live.read() if self.live else self.cap.read()
            if not ok:
                break
            yield frame, [], []

    def close(self):
        if self.live is not None:
            self.live.stop()
            self.live.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


def rect(img, box, color, t=1):
    x, y, w, h = (int(v) for v in box)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, t, cv2.LINE_AA)


def label(img, text, org, color, scale=0.5, t=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2 * t + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, t, cv2.LINE_AA)


def side_panels(det, prev_gray, height):
    """Gökyüzü maskesi, top-hat yanıtı ve kare farkı; üst üste, verilen yükseklikte."""
    g = det.gen.debug["gray"]
    sky = det.gen.debug.get("sky")
    th = tophat_response(g, det.cfg["tophat"]["se_size"], det.cfg["tophat"]["polarity"])
    mo = motion_response(prev_gray, g) if prev_gray is not None and prev_gray.shape == g.shape else np.zeros_like(g)
    tiles = []
    for name, im in (("gokyuzu maskesi", sky if sky is not None else np.zeros_like(g)),
                     ("top-hat yaniti", cv2.normalize(th, None, 0, 255, cv2.NORM_MINMAX)),
                     ("kare farki", cv2.normalize(mo, None, 0, 255, cv2.NORM_MINMAX))):
        h = height // 3
        w = int(im.shape[1] * h / im.shape[0])
        t = cv2.cvtColor(cv2.resize(im.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        t[0:26, 0:cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 12] //= 3
        cv2.putText(t, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    col = np.vstack(tiles)
    if col.shape[0] < height:
        col = np.vstack([col, np.zeros((height - col.shape[0], col.shape[1], 3), np.uint8)])
    return col


def add_strip(vis, lines):
    """Bilgi satırları görüntünün altındaki ayrı şeritte: gökyüzündeki hedefin üstünü örtmesin."""
    strip = np.full((22 * len(lines) + 12, vis.shape[1], 3), 24, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(strip, t, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([vis, strip])


def banner(vis, text):
    """Görüntünün ortasına yarı saydam uyarı bandı (duraklatıldı, video bitti)."""
    out = vis.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    y = vis.shape[0] // 2
    out[y - th - 16:y + 16] = (out[y - th - 16:y + 16] * 0.35).astype(np.uint8)
    cv2.putText(out, text, ((vis.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render(frame, det, dets, probs, boxes, confirmed, gts, birds, bird_idx):
    vis = frame.copy()
    lw = max(1, round(frame.shape[1] / 960))
    for b, p in zip(boxes, probs):
        is_bird = bird_idx is not None and int(np.argmax(p)) == bird_idx
        rect(vis, b, (255, 160, 0) if is_bird else (150, 150, 150), lw)
    for g in gts:
        rect(vis, g, (0, 200, 0), lw)
    for b in birds:
        rect(vis, b, (255, 80, 0), lw)
    conf_set = {tuple(b) for b, _ in confirmed}
    for d in dets:
        onay = tuple(d.box) in conf_set
        col = (0, 0, 255) if onay else (0, 220, 255)
        rect(vis, d.box, col, 2 * lw + (1 if onay else 0))
        label(vis, f"drone {d.prob:.2f}", (int(d.box[0]), max(int(d.box[1]) - 6, 12)), col, 0.5 * lw, lw)
    return vis


def run(args, det, src, show, writer_box):
    """Bir kaynağı baştan sona işler. Dönüş: 'quit', 'open' ya da 'end'."""
    tf = None
    if args.temporal:
        k, n = (int(v) for v in args.temporal.split("/"))
        tf = TemporalFilter(n, k)
    classes = det.clf.classes
    bird_idx = classes.index("bird") if "bird" in classes else None
    det.reset()
    times, n_frames, last = [], 0, None
    keys = "bosluk: duraklat | p: panel | o: dosya ac | r: bastan | f: tam ekran | q: cik"
    frame_dt = 1.0 / src.fps
    for frame, gts, birds in src:
        t_show = time.perf_counter()
        prev_gray = det.gen.prev_gray
        t0 = time.perf_counter()
        dets, probs, boxes = det(frame)
        confirmed = tf([(d.box, d.prob) for d in dets]) if tf else [(d.box, d.prob) for d in dets]
        times.append(time.perf_counter() - t0)
        n_frames += 1

        vis = render(frame, det, dets, probs, boxes, confirmed, gts, birds, bird_idx)
        s = args.width / vis.shape[1]
        vis = cv2.resize(vis, (args.width, int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
        if args.panels:
            vis = np.hstack([vis, side_panels(det, prev_gray, vis.shape[0])])
        tm = det.timings
        mean_ms = 1000 * float(np.mean(times[-30:]))
        lines = [f"{src.name[:40]}  {frame.shape[1]}x{frame.shape[0]} | aday {1000 * tm['aday']:.1f} ms | "
                 f"kirpma {1000 * tm['kırpma']:.1f} ms | cnn {1000 * tm['cnn']:.1f} ms",
                 f"toplam {mean_ms:.1f} ms -> {1000 / mean_ms:.0f} FPS (CPU, {args.threads} is parcacigi) | "
                 f"{tm['n_aday']} aday | onayli drone: {len(confirmed)} | kare {n_frames} | gorus: {GORUS[det.gen.condition]}"]
        if show:
            lines.append(keys)
        vis = add_strip(vis, lines)
        last = vis

        if args.out:
            if writer_box[0] is None:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                writer_box[0] = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), src.fps,
                                                (vis.shape[1], vis.shape[0]))
                writer_box[1] = (vis.shape[1], vis.shape[0])
            # panel açılıp kapanınca boyut değişir; kayıt ilk karenin boyutunda kalır
            out = vis if (vis.shape[1], vis.shape[0]) == writer_box[1] else cv2.resize(vis, writer_box[1])
            writer_box[0].write(out)
        if show:
            cv2.imshow(WINDOW, vis)
            # kaynağın kendi hızından hızlı oynatma
            wait = max(1, int(1000 * (frame_dt - (time.perf_counter() - t_show))))
            act = handle_key(cv2.waitKey(wait) & 0xFF, args, vis)
            if act:
                print_summary(times, n_frames, args)
                return act
    print_summary(times, n_frames, args)
    if show and last is not None:
        cv2.imshow(WINDOW, banner(last, "bitti  |  r: bastan   o: dosya ac   q: cik"))
        while True:
            act = handle_key(cv2.waitKey(100) & 0xFF, args, last, ended=True)
            if act:
                return act
    return "end"


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def toggle_fullscreen():
    full = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)


def handle_key(key, args, vis, ended=False):
    """Tuşa göre eylem: 'quit' / 'open' / 'restart' ya da None (oynatmaya devam)."""
    if key in (27, ord("q")) or window_closed():
        return "quit"
    if key == ord("o"):
        return "open"
    if key == ord("r"):
        return "restart"
    if key == ord("p"):
        args.panels = not args.panels  # bir sonraki karede uygulanır
    elif key == ord("f"):
        toggle_fullscreen()
    elif key == ord(" ") and not ended:
        cv2.imshow(WINDOW, banner(vis, "duraklatildi  |  bosluk: surdur"))
        while True:
            k = cv2.waitKey(100) & 0xFF
            if k == ord(" "):
                cv2.imshow(WINDOW, vis)
                return None
            if k == ord("f"):
                toggle_fullscreen()
            elif k == ord("p"):
                args.panels = not args.panels
            elif k in (27, ord("q"), ord("o"), ord("r")) or window_closed():
                return handle_key(k, args, vis, ended=True)
    return None


def print_summary(times, n_frames, args):
    if times:
        m = float(np.mean(times[5:] or times))
        print(f"{n_frames} kare | ortalama tespit süresi {1000 * m:.1f} ms -> {1 / m:.1f} FPS"
              + (f" | çıktı: {args.out}" if args.out else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--input")
    src.add_argument("--camera", type=int)
    src.add_argument("--dut")
    src.add_argument("--fbd")
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_negatif"),
                    help="CNN (zor negatifsiz tüm hava: models/cnn3mb_tumhava; temiz hava: models/cnn3mb)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "tum_hava.yaml"), help="ayar (uyarlamasız: configs/default.yaml)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--motion-min", type=float, default=0.75, help="<0 = hareket koşulu kapalı")
    ap.add_argument("--temporal", default="3/5", help="k/n; boş = kapalı")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--width", type=int, default=960, help="çıktı genişliği")
    ap.add_argument("--fps", type=float, default=25, help="görüntü ve veri seti kaynakları için oynatma hızı")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--panels", action="store_true", help="sağda ara çıktıları göster")
    ap.add_argument("--out", help="çıktı .mp4")
    ap.add_argument("--show", action="store_true", help="canlı pencere")
    args = ap.parse_args()

    kind, value = next(((k, getattr(args, k)) for k in ("input", "camera", "dut", "fbd")
                        if getattr(args, k) is not None), (None, None))
    picked = kind is None
    if picked:
        value = pick_file()
        if not value:
            sys.exit("dosya seçilmedi")
        kind = "input"
    show = args.show or picked

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cv2.setNumThreads(args.threads)
    det = Detector(cfg, args.run, "opencv", "cpu", args.threads, args.threshold, 0.5,
                   None if args.motion_min < 0 else args.motion_min)
    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    writer_box = [None, None]  # (VideoWriter, kare boyutu)
    while True:
        source = Source(args, kind, value)
        act = run(args, det, source, show, writer_box)
        source.close()
        if act == "open":
            new = pick_file(str(Path(value).parent) if kind == "input" else None)
            if new:
                kind, value = "input", new
            continue
        if act == "restart":
            continue
        break
    if writer_box[0]:
        writer_box[0].release()
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
