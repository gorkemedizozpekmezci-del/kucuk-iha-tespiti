"""Aday üretimini bir görüntü, klasör veya video üzerinde çalıştır ve sonucu görselleştir.

Örnekler:
  python scripts/run_candidates.py --input ornek.jpg --show
  python scripts/run_candidates.py --input video.mp4 --out outputs/aday.mp4
  python scripts/run_candidates.py --input data/raw/dut/detection/images --out outputs/aday --debug
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drone.boxes import scale_box  # noqa: E402
from drone.candidates import CandidateGenerator  # noqa: E402

COLORS = {"tophat": (0, 200, 255), "motion": (255, 120, 0)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def draw(frame, cands, scale):
    out = frame.copy()
    for c in cands:
        x, y, w, h = scale_box(c.box, scale)
        cv2.rectangle(out, (x, y), (x + w, y + h), COLORS[c.source], 2)
    cv2.putText(out, f"{len(cands)} aday", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return out


def debug_panel(dbg):
    """Ara adımları (gri, gökyüzü maskesi, yanıt, maske) yan yana tek görüntüde göster."""
    tiles = [dbg["gray"]]
    for k in ("sky", "tophat0_resp", "tophat0_mask", "tophat1_mask", "tophat2_mask", "motion_resp", "motion_mask"):
        if k in dbg:
            im = dbg[k]
            if k.endswith("resp"):
                im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX)
            tiles.append(im)
    h = 360
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
    return np.hstack(tiles)


def iter_frames(path):
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                yield f.stem, cv2.imread(str(f)), True
    elif p.suffix.lower() in IMG_EXT:
        yield p.stem, cv2.imread(str(p)), True
    else:
        cap = cv2.VideoCapture(str(p))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"{p.stem}_{i:05d}", frame, False
            i += 1
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "default.yaml"))
    ap.add_argument("--out", help="video için .mp4 dosyası, görüntüler için klasör")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--debug", action="store_true", help="ara adım panellerini de kaydet")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    gen = CandidateGenerator(cfg)
    writer, n, t_total, n_cands = None, 0, 0.0, 0

    for name, frame, independent in iter_frames(args.input):
        if frame is None:
            continue
        if independent:
            gen.reset()  # bağımsız görüntülerde hareket kaynağı kullanılmaz
        t0 = time.perf_counter()
        cands, scale = gen(frame)
        t_total += time.perf_counter() - t0
        n += 1
        n_cands += len(cands)
        vis = draw(frame, cands, scale)

        if args.out:
            out = Path(args.out)
            if out.suffix.lower() == ".mp4":
                if writer is None:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 25, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            else:
                out.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / f"{name}.jpg"), vis)
                if args.debug:
                    cv2.imwrite(str(out / f"{name}_debug.jpg"), debug_panel(gen.debug))
        if args.show:
            cv2.imshow("adaylar", vis)
            if args.debug:
                cv2.imshow("ara adimlar", debug_panel(gen.debug))
            if cv2.waitKey(0 if independent else 1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if n:
        print(f"{n} kare | ort. {n_cands / n:.1f} aday/kare | ort. {1000 * t_total / n:.1f} ms/kare ({n / t_total:.1f} FPS)")


if __name__ == "__main__":
    main()
