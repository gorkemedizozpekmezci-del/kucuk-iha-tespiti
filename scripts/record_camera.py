"""Kameradan ham video kaydı (zor negatif verisi için: drone olmayan sahneler).

Kayıt işaretsiz, kameranın kendi çözünürlüğünde yapılır; önizleme penceresindeki yazılar dosyaya girmez.
Varsayılan klasör data/raw/negatif (git'e eklenmez). Kayıt 3 saniyelik geri sayımla başlar; q / Esc erken bitirir.

Örnek:
  python scripts/record_camera.py --name oda_1 --seconds 90
  python scripts/record_camera.py --name oda_test --seconds 60 --camera 0
"""
import argparse
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="dosya adı (uzantısız)")
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "negatif"))
    ap.add_argument("--countdown", type=float, default=3)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.name}.mp4"
    if path.exists():
        raise SystemExit(f"{path} zaten var; başka bir --name verin")

    cap = cv2.VideoCapture(args.camera)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"kamera {args.camera} açılamadı")
    H, W = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 <= fps <= 120 else 30.0
    win = "Kayit (q: bitir)"
    t_start = time.time() + args.countdown
    writer, n = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("kameradan kare okunamadı, kayıt bitti")
            break
        now = time.time()
        view = frame.copy()
        if now < t_start:
            cv2.putText(view, f"Kayit {int(t_start - now) + 1} sn sonra basliyor", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        else:
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
                t_start = now
            writer.write(frame)
            n += 1
            el = now - t_start
            cv2.circle(view, (20, 22), 8, (0, 0, 255), -1)
            cv2.putText(view, f"KAYIT {el:4.0f} / {args.seconds:.0f} sn", (36, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if el >= args.seconds:
                break
        cv2.imshow(win, view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if n:
        print(f"kaydedildi: {path} ({n} kare, {W}x{H}, ~{fps:.0f} kare/sn)")
    else:
        print("kayıt yapılmadı")


if __name__ == "__main__":
    main()
