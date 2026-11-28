"""Demo: bir video üzerinde uçtan uca tespit, açıklamalı çıktı videosu (H5).

Kaynaklar (biri seçilir):
  --input  video dosyası, görüntü klasörü ya da tek görüntü
  --camera kamera numarası (ör. 0)
  --dut    DUT takip videosu adı (ör. video13); yer gerçeği yeşil çizilir
  --fbd    FBD-SV-2024 test videosu adı; kuş etiketleri mavi çizilir

Çizimler:
  ince gri     : aday bölgeler (klasik aşama)
  ince mavi    : CNN'in kuş dediği adaylar
  sarı         : drone tespiti (henüz onaylanmamış)
  kırmızı      : onaylanmış drone tespiti (hareket koşulu + zamansal doğrulama)
  yeşil        : yer gerçeği (veri seti girişlerinde)
Sol üstte aşama süreleri ve FPS (yalnız tespit hattı; okuma ve çizim hariç).
--panels ile sağda ara çıktılar gösterilir: gökyüzü maskesi, top-hat yanıtı, kare farkı.

Örnekler:
  python scripts/demo.py --dut video13 --out outputs/demo/video13.mp4
  python scripts/demo.py --fbd <video> --out outputs/demo/kus.mp4 --panels
  python scripts/demo.py --camera 0 --show
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.candidates import motion_response, tophat_response  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def frames_from(args):
    """(kare, drone kutuları, kuş kutuları) üretir."""
    if args.dut:
        from drone.datasets import dut_tracking
        for i, (p, gts) in enumerate(dut_tracking(args.dut)):
            if args.max_frames and i >= args.max_frames:
                break
            yield cv2.imread(str(p)), gts, []
        return
    if args.fbd:
        from drone.datasets import fbd_frames
        for i, frame, birds in fbd_frames(args.fbd, "val"):
            if args.max_frames and i >= args.max_frames:
                break
            yield frame, [], birds
        return
    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
    else:
        p = Path(args.input)
        if p.is_dir() or p.suffix.lower() in IMG_EXT:
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
            for i, f in enumerate(files):
                if args.max_frames and i >= args.max_frames:
                    break
                yield cv2.imread(str(f)), [], []
            return
        cap = cv2.VideoCapture(str(p))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and i >= args.max_frames):
            break
        yield frame, [], []
        i += 1
    cap.release()


def rect(img, box, color, t=1):
    x, y, w, h = (int(v) for v in box)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, t, cv2.LINE_AA)


def label(img, text, org, color, scale=0.5):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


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


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input")
    src.add_argument("--camera", type=int)
    src.add_argument("--dut")
    src.add_argument("--fbd")
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--motion-min", type=float, default=0.75, help="<0 = hareket koşulu kapalı")
    ap.add_argument("--temporal", default="3/5", help="k/n; boş = kapalı")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--width", type=int, default=960, help="çıktı videosu genişliği")
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--panels", action="store_true", help="sağda ara çıktıları göster")
    ap.add_argument("--out", help="çıktı .mp4")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cv2.setNumThreads(args.threads)
    det = Detector(cfg, args.run, "opencv", "cpu", args.threads, args.threshold, 0.5,
                   None if args.motion_min < 0 else args.motion_min)
    tf = None
    if args.temporal:
        k, n = (int(v) for v in args.temporal.split("/"))
        tf = TemporalFilter(n, k)
    classes = det.clf.classes
    bird_idx = classes.index("bird") if "bird" in classes else None

    writer, times, n_frames = None, [], 0
    for frame, gts, birds in frames_from(args):
        prev_gray = det.gen.prev_gray
        t0 = time.perf_counter()
        dets, probs, boxes = det(frame)
        raw = [(d.box, d.prob) for d in dets]
        confirmed = tf(raw) if tf else raw
        dt = time.perf_counter() - t0
        times.append(dt)
        n_frames += 1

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
        for b, p in raw:
            onay = tuple(b) in conf_set
            col = (0, 0, 255) if onay else (0, 220, 255)
            rect(vis, b, col, 2 * lw + (1 if onay else 0))
            label(vis, f"drone {p:.2f}", (int(b[0]), max(int(b[1]) - 6, 12)), col, 0.5 * lw)

        s = args.width / vis.shape[1]
        vis = cv2.resize(vis, (args.width, int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
        tm = det.timings
        mean_ms = 1000 * float(np.mean(times[-30:]))
        lines = [f"aday {1000 * tm['aday']:.1f} ms | kirpma {1000 * tm['kırpma']:.1f} ms | cnn {1000 * tm['cnn']:.1f} ms",
                 f"toplam {mean_ms:.1f} ms -> {1000 / mean_ms:.0f} FPS (CPU, {args.threads} is parcacigi) | {tm['n_aday']} aday",
                 f"onayli drone: {len(confirmed)}   kare {n_frames}"]
        lines.insert(0, f"giris {frame.shape[1]}x{frame.shape[0]}")
        box_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for t in lines) + 16
        top = vis[0:22 * len(lines) + 8, 0:box_w]
        top[:] = (top * 0.35).astype(np.uint8)  # yarı saydam koyu zemin
        for i, t in enumerate(lines):
            cv2.putText(vis, t, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if args.panels:
            vis = np.hstack([vis, side_panels(det, prev_gray, vis.shape[0])])

        if args.out:
            if writer is None:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if args.show:
            cv2.imshow("drone demo", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if times:
        m = float(np.mean(times[5:] or times))
        print(f"{n_frames} kare | ortalama tespit süresi {1000 * m:.1f} ms -> {1 / m:.1f} FPS"
              + (f" | çıktı: {args.out}" if args.out else ""))


if __name__ == "__main__":
    main()
