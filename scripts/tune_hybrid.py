"""Melez ayarlarını (YOLO güveni, yalnız-bizim eşiği, sabit nesne süzgeci, gece kuralı, sürü kuralı) test dışı
ayar verisinde tarar. Pahalı kısım (bizim sistem ve YOLO11n) her kare için bir kez çalışır ve önbelleğe yazılır;
birleştirme, süzgeçler ve zamansal doğrulama (varsayılan 3/5) önbellekten her ayar için yeniden oynatılır.

Ayar kümeleri (hiçbiri test kümelerinde kullanılmaz):
  hava    : DUT takip ayar videoları (09, 10, 11, 12, 14, 15, 17, 18; ilk 200 kare), temiz + benzetimli sis / gece /
            yağmur / kar, şiddet 1-3 (eval_weather ile aynı benzetim ve tohum)
  antiuav : Anti-UAV RGB doğrulama videoları (ilk 120 kare; nişangâh silinmiş, scripts/make_antiuav_e2e.py --split val)
  negatif : drone olmayan ayar videoları (kuş, ağaç, gün batımı; ilk 300 kare): her tespit yanlış alarmdır

Kullanım:
  python scripts/tune_hybrid.py cache --sets hava antiuav negatif --weights runs/yolo/yolo11n_gercek/weights/best.pt
  python scripts/tune_hybrid.py grid
  (--imgsz 1280: YOLO giriş boyutu; önbellek adına _g1280 eklenir)
Önbellek: runs/tune_cache/<küme>_<ağırlık adı>[_g<giriş>].pkl
"""
import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace as N

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drone.evaluate import background_clutter, background_tag, is_hit  # noqa: E402
from drone.hybrid import (FlockFilter, LowConfGate, NightMoverFilter, StaticFilter, YoloDetector, fuse,  # noqa: E402
                          merge_yolo, ours_only_threshold, suppress_birds)
from drone.temporal import TemporalFilter  # noqa: E402

CACHE = ROOT / "runs" / "tune_cache"
HAVA_VIDEOS = "video09,video10,video11,video12,video14,video15,video17,video18"
NEG_VIDEOS = ["kus_guvercin_4457022", "kus_suru_4044339", "agac_alt_8101442", "agac_sogut_20177559",
              "agac_uzun_8573570", "agac_yaprak_3027204", "bugulu_gunbatimi_5191968"]
YOLO_MIN_CONF = 0.1


# ------------------------------------------------------------------ önbellek

def sequences(name):
    """-> [(grup, [(kare üretici, gts, etiketler)])]; kare üretici çağrılınca BGR kare döndürür."""
    if name == "hava":
        import eval_weather as ew
        from drone.datasets import dut_tracking
        from drone.weather import KINDS
        frames = []
        for v in HAVA_VIDEOS.split(","):
            items = []
            for i, (p, gts) in enumerate(dut_tracking(v)):
                if i >= 200:
                    break
                gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                items.append((p, gts, [background_tag(background_clutter(gray, g)) for g in gts]))
            frames.append(items)
        out = []
        for kind in ["temiz", *KINDS]:
            for sev in [0] if kind == "temiz" else [1, 2, 3]:
                for vi, items in enumerate(frames):
                    sim = ew.make_sim(kind, sev, 0 + vi)
                    seq = [((lambda p=p, sim=sim: sim(cv2.imread(str(p))) if sim else cv2.imread(str(p))), gts, tags)
                           for i, (p, gts, tags) in enumerate(items) if sim is None or ew.sim_keep(sim, i)]
                    out.append((f"{kind}{sev or ''}", seq))
        return out
    if name == "antiuav":
        out = []
        for d in sorted((ROOT / "data" / "e2e_antiuav_val").glob("*_*")):
            labels = json.loads((d / "labels.json").read_text())
            seq = [((lambda p=d / f"{i:05d}.jpg": cv2.imread(str(p))), [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in g],
                    None) for i, g in enumerate(labels)]
            out.append((d.name.split("_", 1)[0], seq))
        return out
    if name == "negatif":
        out = []
        for v in NEG_VIDEOS:
            cap = cv2.VideoCapture(str(ROOT / "data" / "raw" / "negatif_web" / f"{v}.mp4"))
            frames = []
            while len(frames) < 300:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            out.append(("kus" if v.startswith("kus") else "diger", [((lambda f=f: f), [], None) for f in frames]))
        return out
    raise ValueError(name)


def cache_name(name, args):
    wname = Path(args.weights).parent.parent.name
    return CACHE / f"{name}_{wname}{'' if args.imgsz == 640 else f'_g{args.imgsz}'}.pkl"


def cache(args):
    import eval_weather as ew
    ours = ew.Ours(N(config=str(ROOT / "configs" / "tum_hava.yaml"), enhance="", set=None, night_threshold=None,
                     run=str(ROOT / "models" / "cnn3mb_zor2"), threads=4, threshold=0.5, motion_min=0.75))
    yolo = YoloDetector(args.weights, conf=YOLO_MIN_CONF, device="0", imgsz=args.imgsz)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        path = cache_name(name, args)
        if path.exists():
            print("var:", path)
            continue
        recs = []
        for gi, (group, seq) in enumerate(sequences(name)):
            ours.reset()
            frames = []
            for get, gts, tags in seq:
                img = get()
                dets, _ = ours(img)
                det = ours.det
                y = [(tuple(b), s, det.box_activity(b)) for b, s in yolo(img)]
                frames.append(dict(ours=[(tuple(b), p) for b, p in dets], yolo=y, moving=bool(det.gen.cam_moving),
                                   birds=[(tuple(b), s) for b, s in yolo.last_birds],
                                   weak=[(tuple(d.box), float(d.prob)) for d in getattr(det, "weak_dets", [])],
                                   timings={k: det.timings.get(k, 0) for k in ("n_det", "n_drone")},
                                   gts=[tuple(g) for g in gts], tags=tags))
            recs.append((group, frames))
            print(f"{name} {gi + 1} {group} {len(frames)} kare", flush=True)
        with open(path, "wb") as f:
            pickle.dump(recs, f)


# ------------------------------------------------------------------ oynatma

def replay(recs, conf, oom, static, night, flock, bird=None, temporal="3/5", max_area=None, shapes=None, gate=""):
    """-> {grup: dict(n, hit, karmasik_n, karmasik_hit, fp, frames, alarm_frames, gecikme)}

    temporal: "k/n" zamansal doğrulama (n karenin k tanesinde görülmeli); "1/1" = doğrulama yok.
    max_area: YOLO drone kutusu için kare alanı oranı üst sınırı (shapes: recs ile aynı sırada (yükseklik, genişlik)).
    gecikme: her dizide drone'un ilk göründüğü kareden ilk onaylı yakalamaya kadar geçen kare sayısı
    (hiç yakalanmazsa None). gate: LowConfGate tanımı (src/drone/hybrid.py), boş = kapalı."""
    k, n = (int(v) for v in temporal.split("/"))
    res = {}
    for gi, (group, frames) in enumerate(recs):
        st, nm, fl = StaticFilter.from_spec(static), NightMoverFilter.from_spec(night), FlockFilter.from_spec(flock)
        tf = TemporalFilter(n, k)
        lg = LowConfGate.from_spec(gate)
        amax = None if max_area is None or shapes is None else max_area * shapes[gi][0] * shapes[gi][1]
        m = res.setdefault(group, dict(n=0, hit=0, karmasik_n=0, karmasik_hit=0, fp=0, frames=0, alarm_frames=0,
                                       gecikme=[]))
        first_gt = first_hit = None
        for fi, fr in enumerate(frames):
            act = {b: a for b, _, a in fr["yolo"]}
            o = ours_only_threshold(oom, fr["moving"])
            ys = [(b, s) for b, s, _ in fr["yolo"] if s >= conf and (amax is None or b[2] * b[3] <= amax)]
            ys = suppress_birds(ys, [(b, s) for b, s in fr.get("birds", []) if s >= conf], bird)
            fused = fuse(fr["ours"], ys, o)
            if lg is not None:
                fused = lg(fused, shapes[gi][0] * shapes[gi][1], lambda b: act.get(tuple(b)))
            if st is not None:
                fused = st(fused, fr["moving"], lambda b: act.get(tuple(b)))
            if nm is not None:
                fused = nm(fused, [N(box=b, prob=p) for b, p in fr["weak"]], o, fr["moving"])
            if fl is not None:
                fused = fl(fused, fr["timings"])
            boxes = [b for b, _ in tf([(b, s) for b, s, _ in fused])]
            m["frames"] += 1
            m["alarm_frames"] += bool(boxes)
            m["fp"] += sum(1 for b in boxes if not is_hit(b, fr["gts"]))
            if fr["gts"] and first_gt is None:
                first_gt = fi
            for i, g in enumerate(fr["gts"]):
                h = is_hit(g, boxes)
                m["n"] += 1
                m["hit"] += h
                if h and first_hit is None:
                    first_hit = fi
                if fr["tags"] is not None and fr["tags"][i] != "sade":
                    m["karmasik_n"] += 1
                    m["karmasik_hit"] += h
        if first_gt is not None:
            m["gecikme"].append(None if first_hit is None else first_hit - first_gt)
    return res


def delay_stats(res, keys):
    """-> (yakalanan dizilerde ortalama ilk yakalama gecikmesi [kare], hiç yakalanmayan dizi sayısı)"""
    ds = [d for k in keys for d in res[k]["gecikme"]]
    got = [d for d in ds if d is not None]
    return (sum(got) / len(got) if got else float("nan")), len(ds) - len(got)


def frame_shapes(name):
    """Her dizinin ilk karesinin (yükseklik, genişlik) değeri; sequences() ile aynı sırada."""
    if name == "negatif":  # sequences() tüm kareleri belleğe alır; boyut için video bilgisi yeter
        out = []
        for v in NEG_VIDEOS:
            cap = cv2.VideoCapture(str(ROOT / "data" / "raw" / "negatif_web" / f"{v}.mp4"))
            out.append((int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
            cap.release()
        return out
    return [seq[0][0]().shape[:2] for _, seq in sequences(name)]


def combine(recs, recs2, conf, conf2):
    """İki modelin önbelleğini kare kare birleştirir (src/drone/hybrid.py:merge_yolo); eşikler burada uygulanır."""
    out = []
    for (g, frames), (g2, frames2) in zip(recs, recs2):
        assert g == g2 and len(frames) == len(frames2), (g, g2)
        fs = []
        for fr, fr2 in zip(frames, frames2):
            act = {b: a for b, _, a in fr["yolo"] + fr2["yolo"]}
            ys = merge_yolo([(b, s) for b, s, _ in fr["yolo"] if s >= conf], [(b, s) for b, s, _ in fr2["yolo"] if s >= conf2])
            fs.append(dict(fr, yolo=[(b, s, act[b]) for b, s in ys], birds=[]))
        out.append((g, fs))
    return out


def grid(args):
    data = {n: pickle.load(open(cache_name(n, args), "rb")) for n in ("hava", "antiuav", "negatif")}
    data2 = None
    if args.weights2:
        a2 = argparse.Namespace(weights=args.weights2, imgsz=args.imgsz2)
        data2 = {n: pickle.load(open(cache_name(n, a2), "rb")) for n in data}
    confs2 = [float(v) for v in args.confs2.split(",")] if data2 else [None]
    confs = [float(v) for v in args.confs.split(",")]
    ooms = [float(v) for v in args.ooms.split(",")]
    statics = args.statics.split(",")
    nights = args.nights.split(",")
    flocks = args.flocks.split(",")
    birds = [None if v == "" else float(v) for v in args.birds.split(",")]
    temporals = args.temporals.split(",")
    gates = args.gates.split(",")
    max_area = args.max_area if args.max_area > 0 else None
    shapes = {n: frame_shapes(n) for n in data} if max_area is not None or any(gates) else {n: None for n in data}
    rows = []
    for conf, conf2, oom, st, ni, fl, bd, tp, gt in itertools.product(confs, confs2, ooms, statics, nights, flocks, birds,
                                                                      temporals, gates):
        r = {"conf": conf, "conf2": conf2, "oom": oom, "static": st, "night": ni, "flock": fl, "bird": bd,
             "temporal": tp, "max_area": max_area, "gate": gt}
        kw = dict(temporal=tp, max_area=max_area, gate=gt)
        d = data if data2 is None else {n: combine(data[n], data2[n], conf, conf2) for n in data}
        rc = conf if data2 is None else 0.0
        h = replay(d["hava"], rc, oom, st, ni, fl, bd, shapes=shapes["hava"], **kw)
        tot = lambda keys, a: sum(h[k][a] for k in keys)  # noqa: E731
        allk = list(h)
        r["hava_duy"] = tot(allk, "hit") / tot(allk, "n")
        r["hava_karm"] = tot(allk, "karmasik_hit") / tot(allk, "karmasik_n")
        r["hava_ya"] = tot(allk, "fp") / tot(allk, "frames")
        r["hava_gecikme"], r["hava_kacan_dizi"] = delay_stats(h, allk)
        for kind in ("temiz", "sis", "gece", "yagmur", "kar"):
            ks = [k for k in allk if k.rstrip("123") == kind]
            r[f"{kind}_karm"] = tot(ks, "karmasik_hit") / max(tot(ks, "karmasik_n"), 1)
            r[f"{kind}_ya"] = tot(ks, "fp") / tot(ks, "frames")
        a = replay(d["antiuav"], rc, oom, st, ni, fl, bd, shapes=shapes["antiuav"], **kw)
        for k in ("gece", "gunduz"):
            r[f"au_{k}_duy"] = a[k]["hit"] / max(a[k]["n"], 1)
            r[f"au_{k}_ya"] = a[k]["fp"] / a[k]["frames"]
        r["au_gecikme"], r["au_kacan_dizi"] = delay_stats(a, list(a))
        n = replay(d["negatif"], rc, oom, st, ni, fl, bd, shapes=shapes["negatif"], **kw)
        for k in ("kus", "diger"):
            r[f"neg_{k}_alarm"] = n[k]["alarm_frames"] / n[k]["frames"]
        rows.append(r)
        print(json.dumps(r), flush=True)
    out = ROOT / "outputs" / "tune_hybrid"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--sets", nargs="+", default=["hava", "antiuav", "negatif"])
    c.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_gercek" / "weights" / "best.pt"))
    c.add_argument("--imgsz", type=int, default=640, help="YOLO giriş boyutu")
    g = sub.add_parser("grid")
    g.add_argument("--weights", default=str(ROOT / "runs" / "yolo" / "yolo11n_gercek" / "weights" / "best.pt"))
    g.add_argument("--confs", default="0.25,0.35,0.45")
    g.add_argument("--ooms", default="0.7,0.8,0.9,inf")
    g.add_argument("--statics", default=",25/5,25/10")
    g.add_argument("--nights", default=",25/5")
    g.add_argument("--flocks", default="det:4,")
    g.add_argument("--birds", default="", help="kuş bastırma payları, ör. ',0,0.1' (boş öğe = kapalı)")
    g.add_argument("--imgsz", type=int, default=640, help="önbellekteki YOLO giriş boyutu")
    g.add_argument("--weights2", default="", help="ikinci YOLO (önbelleği olmalı); verilirse iki modelin kutuları birleşir")
    g.add_argument("--imgsz2", type=int, default=640)
    g.add_argument("--confs2", default="0.25")
    g.add_argument("--temporals", default="3/5", help="zamansal doğrulamalar, ör. '3/5,2/5,2/3,1/1' (1/1 = kapalı)")
    g.add_argument("--gates", default="", help="düşük güven kapıları (LowConfGate), virgülle; boş öğe = kapalı")
    g.add_argument("--max-area", type=float, default=0.2, help="YOLO drone kutusu alan oranı sınırı (<=0 kapalı)")
    g.add_argument("--tag", default="tarama")
    a = ap.parse_args()
    {"cache": cache, "grid": grid}[a.cmd](a)


if __name__ == "__main__":
    main()
