"""YOLO11n 1280 modelinin zayıf yönleri için ek eğitim seti: kötü havada kuş, yağmurlu / karlı ağaç, gece karmaşık arka plan.

Önceki zor örnek ince ayarı (scripts/make_yolo_hard_examples.py) var olan görüntülerin ağırlığını artırmıştı; dal ve
kuş hatası düzelmedi. Burada yeni örnek üretilir (yalnız eğitim bölümlerinden; test videoları hiç girmez):
  kus     : FBD-SV ve kuş videosu kareleri + yapay hava (gece / yağmur / kar / sis); kuş videolarının eksik etiketleri
            1280 modelle yenilenir (drone içermezler: bulunan her kutu kuş sayılır)
  agac    : iki ağaç videosu (agac_uzun, agac_sogut), yarısı yapay havalı, yatay kareden dikey kesitlerle; boş etiket.
            agac_alt ve agac_yaprak eğitime girmez: yanlış alarmın görülmemiş ağaçta azaldığını ölçmek için ayrılır
  gece    : karmaşık arka planlı DUT eğitim görüntüleri, gece (şiddet 1-3) ve daha az oranda yağmur / kar
  tekrar  : temel eğitim setinden rastgele örnek (unutmaya karşı); Mendeley'in yakın çekim drone'larının hepsi
(Gökyüzündeki drone'ları kesip ağaç karelerine yapıştırmak da denendi: kesikler yapay durdu ya da yaprakta kayboldu,
yanlış etiket öğretmesin diye bırakıldı.)
Doğrulama: temel doğrulamadan örnek + FBD val kuşları ve karmaşık DUT val görüntüleri (yapay havalı) + ayrılan ağaçlar.

Örnek:
  python scripts/make_yolo_weak_dataset.py
Çıktı: data/yolo_zayif/{images,labels}/{train,val}, tekrar_{train,val}.txt, data/yolo_zayif.yaml
"""
import argparse
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.evaluate import background_clutter, background_tag  # noqa: E402
from drone.weather import WeatherSim  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "data" / "yolo_zayif"
WEB = DATA / "raw" / "negatif_web"
TREES = {"train": ["agac_uzun_8573570", "agac_sogut_20177559"], "val": ["agac_alt_8101442", "agac_yaprak_3027204"]}
BASE = {"train": ["yolo_hava", "yolo_negatif", "yolo_kus", "yolo_kus", "yolo_kus", "yolo_gercek"],
        "val": ["yolo_hava", "yolo_negatif", "yolo_kus", "yolo_gercek"]}


def label_of(p):
    return p.parents[2] / "labels" / p.parent.name / (p.stem + ".txt")


def boxes_of(p, w, h, cls="0"):
    q = label_of(p)
    rows = [r.split() for r in q.read_text().splitlines()] if q.exists() else []
    return [((float(x) - float(bw) / 2) * w, (float(y) - float(bh) / 2) * h, float(bw) * w, float(bh) * h)
            for c, x, y, bw, bh in (r[:5] for r in rows if len(r) >= 5) if c == cls]


def save(img, text, split, name):
    s = 1280 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    (OUT / "labels" / split / f"{name}.txt").write_text(text)


def weather(img, kinds, rng, sev=(1, 2, 3)):
    k = kinds[rng.integers(len(kinds))]
    return WeatherSim(k, int(rng.choice(sev)), seed=int(rng.integers(1 << 30)))(img), k


def clutter_job(p):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    bs = boxes_of(p, g.shape[1], g.shape[0])
    return p, bool(bs) and any(background_tag(background_clutter(g, b)) != "sade" for b in bs)


def visible(img, box, thr=7):
    """Nesne çevresinden seçiliyor mu? (gece-3'te görünmeyen nesnenin etiketi modele gürültü öğretir)"""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    x, y, w, h = (int(round(v)) for v in box)
    m = max(w, h) // 2 + 4
    ring = g[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
    inner = g[max(0, y):y + h, max(0, x):x + w]
    return inner.size > 0 and np.percentile(np.abs(inner - np.median(ring)), 85) >= thr


def weather_job(a):
    """Yapay hava ekler; drone görünmüyorsa şiddeti düşürür, yine görünmüyorsa görüntüyü atar. Görünmeyen kuş etiketi silinir."""
    p, split, kinds, seed, pre, rows = a
    rng = np.random.default_rng(seed)
    src = cv2.imread(str(p))
    H, W = src.shape[:2]
    k, sev = kinds[rng.integers(len(kinds))], int(rng.integers(1, 4))
    if rows is None:
        q = label_of(p)
        rows = q.read_text().splitlines() if q.exists() else []
    rows = [r.split()[:5] for r in rows if len(r.split()) >= 5]
    for s in range(sev, 0, -1):
        img, keep, lost = WeatherSim(k, s, seed=seed)(src), [], False
        for r in rows:
            x, y, w, h = (float(v) for v in r[1:])
            if k != "gece" or visible(img, ((x - w / 2) * W, (y - h / 2) * H, w * W, h * H)):
                keep.append(" ".join(r))
            else:
                lost = lost or r[0] == "0"
        if not lost and (keep or not rows):
            save(img, "".join(f"{r}\n" for r in keep), split, f"{pre}_{k}_{p.stem}_{seed % 1000}")
            return f"{pre}_{k}{s}"
    return f"{pre}_{k}_atildi"


def flock_labels(paths, weights):
    """Kuş videoları drone içermez: şimdiki modelin 1280 pikselde bulduğu her kutu (drone ya da kuş) kuş sayılır."""
    from ultralytics import YOLO
    m, out = YOLO(weights), {}
    for p in paths:
        r = m.predict(str(p), imgsz=1280, conf=0.1, iou=0.5, agnostic_nms=True, device="0", verbose=False)[0]
        out[p] = [f"1 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in r.boxes.xywhn.cpu().numpy()]
    return out


def tree_job(a):
    v, split, step, seed = a
    rng, c, i = np.random.default_rng(seed), Counter(), -1
    cap = cv2.VideoCapture(str(WEB / f"{v}.mp4"))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        H, W = f.shape[:2]
        views = [("", f)]
        if W > H and split == "train":
            cw = int(H * 9 / 16)
            x = int(rng.integers(0, W - cw))
            views.append(("_d", f[:, x:x + cw]))
            z = rng.uniform(0.35, 0.7)  # yakın kesit: farklı yaprak ölçeği
            zw, zh = int(W * z), int(H * z)
            x, y = int(rng.integers(0, W - zw)), int(rng.integers(0, H - zh))
            views.append(("_z", f[y:y + zh, x:x + zw]))
        for suf, im in views:
            im, k = weather(im, ["yagmur", "kar", "gece"], rng) if rng.random() < 0.55 else (im, "temiz")
            save(im, "", split, f"agac_{v}_{i:05d}{suf}_{k}")
            c[f"agac_{split}_{k}"] += 1
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--birds", type=int, default=1800)
    ap.add_argument("--night", type=int, default=2200)
    ap.add_argument("--precip", type=int, default=900)
    ap.add_argument("--replay", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_gercek_1280" / "weights" / "best.pt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    if OUT.exists():
        shutil.rmtree(OUT)
    for a in ("images", "labels"):
        for s in ("train", "val"):
            (OUT / a / s).mkdir(parents=True)

    flock = flock_labels([p for s in ("train", "val") for p in sorted((DATA / "yolo_kus" / "images" / s).glob("*.jpg"))],
                         args.weights)

    def pick(xs, n):
        return [xs[i] for i in rng.permutation(len(xs))[:n]]

    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        jobs = []
        for split, nb, nn, np_ in (("train", args.birds, args.night, args.precip), ("val", 350, 350, 150)):
            clean = DATA / "yolo" / "images" / split  # havasız asıllar: iki kat hava binmesin
            fbd = [p for p in sorted(clean.glob("fbd_*.jpg")) if label_of(p).read_text().strip()]
            kus = sorted((DATA / "yolo_kus" / "images" / split).glob("*.jpg"))
            jobs += [(p, split, ["gece", "yagmur", "kar", "sis"], int(rng.integers(1 << 30)), "kus", flock.get(p))
                     for p in pick(fbd, nb) + (kus * 2 if split == "train" else kus)]
            res = list(ex.map(clutter_job, sorted(clean.glob("dut_*.jpg")), chunksize=32))
            hard = [p for p, k in res if k]
            print(f"{split}: FBD kuş {len(fbd)}, DUT karmaşık {len(hard)} / {len(res)}", flush=True)
            n1 = pick(hard, nn)
            jobs += [(p, split, ["gece"], int(rng.integers(1 << 30)), "karmasik", None) for p in n1]
            jobs += [(p, split, ["yagmur", "kar"], int(rng.integers(1 << 30)), "karmasik", None) for p in pick(hard, np_)]
        c = Counter(ex.map(weather_job, jobs, chunksize=8))
        tj = [(v, s, {"agac_sogut_20177559": 10, "agac_uzun_8573570": 3}.get(v, 6), j)
              for s, vs in TREES.items() for j, v in enumerate(vs)]
        for r in ex.map(tree_job, tj):
            c.update(r)
    for split, n in (("train", args.replay), ("val", 2000)):
        ps = [p for d in BASE[split] for p in sorted((DATA / d / "images" / split).glob("*.jpg"))]
        mend = [p for p in ps if p.name.startswith("mend_") and boxes_of(p, 1, 1)] if split == "train" else []
        sel = pick(ps, n) + mend
        (OUT / f"tekrar_{split}.txt").write_text("".join(f"{p.as_posix()}\n" for p in sel))
        c[f"tekrar_{split}"] = len(sel)
    (DATA / "yolo_zayif.yaml").write_text(
        "# Zayıf yön ince ayarı: kötü havada kuş, ağaç, gece karmaşık arka plan (scripts/make_yolo_weak_dataset.py)\n"
        + "".join(f"{s}:\n  - {(OUT / f'tekrar_{s}.txt').as_posix()}\n  - {(OUT / 'images' / s).as_posix()}\n"
                  for s in ("train", "val")) + "names:\n  0: drone\n  1: bird\n", encoding="utf-8")
    for k, v in sorted(c.items()):
        print(f"{k:24s} {v}")
    print("yeni eğitim görüntüsü", len(list((OUT / "images" / "train").glob("*.jpg"))),
          "| yeni doğrulama", len(list((OUT / "images" / "val").glob("*.jpg"))))


if __name__ == "__main__":
    main()
