"""Yapay gökyüzü videosunda aday üretiminin duman testi.

Bulutlu bir gökyüzü üzerinde küçük koyu bir "drone" hareket ettirilir;
isteğe bağlı olarak kamera da kaydırılır (pan). Her karede drone'un en az
bir aday kutuyla yakalanıp yakalanmadığı ölçülür.

Çalıştırma:  python tests/test_synthetic.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.boxes import iou, scale_box  # noqa: E402
from drone.candidates import CandidateGenerator  # noqa: E402

W, H, N = 1280, 720, 60


def make_sky(rng, w, h):
    """Dikey parlaklık geçişi + yumuşak bulut dokusu."""
    grad = np.linspace(200, 150, h, dtype=np.float32)[:, None].repeat(w, 1)
    clouds = cv2.GaussianBlur(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (0, 0), 3)
    clouds = cv2.resize(clouds, (w, h), interpolation=cv2.INTER_CUBIC)
    clouds = clouds / (np.abs(clouds).max() + 1e-6) * 25
    return grad + clouds


def render(sky, cam_dx, drone_xy, rng, size=7):
    """Gökyüzünün kaydırılmış bir penceresini al, drone'u çiz, sensör gürültüsü ekle."""
    frame = sky[:, cam_dx:cam_dx + W].copy()
    x, y = drone_xy
    # drone: küçük gövde + iki kol (yaklaşık size x size/2 piksel)
    cv2.rectangle(frame, (x - size // 2, y - 1), (x + size // 2, y + 1), 60, -1)
    cv2.rectangle(frame, (x - 1, y - size // 3), (x + 1, y + size // 3), 60, -1)
    frame += rng.normal(0, 3, frame.shape)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    gt = (x - size // 2, y - size // 3, size, 2 * (size // 3) + 1)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), gt


def hit(cands, gt, scale):
    """Drone merkezi bir adayın içindeyse ya da IoU > 0.1 ise yakalandı say."""
    gx, gy = gt[0] + gt[2] / 2, gt[1] + gt[3] / 2
    for c in cands:
        x, y, w, h = scale_box(c.box, scale)
        if (x <= gx <= x + w and y <= gy <= y + h) or iou((x, y, w, h), gt) > 0.1:
            return True
    return False


def run(cfg, pan_speed, label):
    rng = np.random.default_rng(0)
    sky = make_sky(rng, W + pan_speed * N + 1, H)
    gen = CandidateGenerator(cfg)
    hits, n_cands = 0, []
    for t in range(N):
        frame, gt = render(sky, pan_speed * t, (200 + 12 * t, 250 + 2 * t), rng)
        cands, scale = gen(frame)
        if t == 0:
            continue  # ilk karede hareket kaynağı yok
        n_cands.append(len(cands))
        if hit(cands, gt, scale):
            hits += 1
    total = N - 1
    print(f"{label:<45} yakalama {hits / total:6.1%} | ort. aday {np.mean(n_cands):5.1f}")
    return hits / total, float(np.mean(n_cands))


def only(cfg, source, compensate=False):
    """Tek bir kaynağı açık bırakan yapılandırma kopyası."""
    c = yaml.safe_load(yaml.safe_dump(cfg))
    c["tophat"]["enabled"] = source in ("tophat", "both")
    c["motion"]["enabled"] = source in ("motion", "both")
    c["motion"]["compensate"] = compensate
    return c


if __name__ == "__main__":
    cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml", encoding="utf-8"))
    results = []
    for pan, cam in ((0, "sabit kamera"), (6, "hareketli kamera")):
        print(f"--- {cam}")
        run(only(cfg, "tophat"), pan, "  yalnız top-hat")
        run(only(cfg, "motion"), pan, "  yalnız hareket")
        if pan:
            run(only(cfg, "motion", True), pan, "  yalnız hareket + telafi")
        results.append(run(only(cfg, "both"), pan, "  ikisi birlikte (varsayılan)"))
    ok = all(r >= 0.9 and c <= 20 for r, c in results)
    print("SONUÇ:", "GEÇTİ" if ok else "KALDI (yakalama >= %90 ve aday <= 20 bekleniyordu)")
    sys.exit(0 if ok else 1)
