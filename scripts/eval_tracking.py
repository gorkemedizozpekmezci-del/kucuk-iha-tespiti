"""İz takibi değerlendirmesi: Kalman filtresi olan ve olmayan takipçi aynı tespitlerle karşılaştırılır.

Her karede tespit bir kez yapılır (hareket koşulu + zamansal 3/5) ve iki takipçiye verilir. DUT takip videolarının
yer gerçeğiyle:
  izlenen kare oranı : drone görünen karelerde, kutusu drone'a eşleşen aktif onaylı iz var mı
                       (Kalman'da görülmeyen karelerde kutu tahmin edilen konumda; Kalman'sızda son konumda kalır)
  iz kopması         : drone'a eşleşen izin numarasının değişme sayısı (aynı drone yeni numara aldı)
  drone başına numara: bir videoda drone'a verilen farklı numara sayısı (ideal: 1)
  yanlış iz          : hiçbir karede drone'a eşleşmeyen onaylı izler; yanlış iz-kare / kare
İsteğe bağlı yapay hava: --weather kar --severity 2. --hints: takip destekli aday (tespit, Kalman izinin tahminini de
CNN'e verir; iki takipçi yine aynı tespitleri alır).

Örnek:
  python scripts/eval_tracking.py --tag temiz
  python scripts/eval_tracking.py --weather kar --severity 2 --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --tag kar2
Çıktı: outputs/tracking/<tag>.json ve .md
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone.datasets import dut_tracking  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.evaluate import is_hit  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402
from drone.tracking import Tracker  # noqa: E402
from drone.weather import WeatherSim  # noqa: E402

OUT = ROOT / "outputs" / "tracking"


class Meter:
    def __init__(self):
        self.gt_frames = self.covered = self.switches = self.frames = self.false_active = 0
        self.ids_per_video, self.false_tracks = [], 0
        self._reset_video()

    def _reset_video(self):
        self.last_id, self.ids, self.all_ids, self.true_ids = None, set(), set(), set()

    def end_video(self):
        self.ids_per_video.append(len(self.ids))
        self.false_tracks += len(self.all_ids - self.true_ids)
        self._reset_video()

    def update(self, tracker, gts):
        self.frames += 1
        act = tracker.active()
        for tr in act:
            self.all_ids.add(tr.id)
        hits = [tr for tr in act if any(is_hit(g, [tr.box]) for g in gts)]
        for tr in hits:
            self.true_ids.add(tr.id)
        self.false_active += sum(1 for tr in act if tr not in hits)
        if gts:
            self.gt_frames += 1
            if hits:
                self.covered += 1
                tid = min(hits, key=lambda t: t.misses).id
                self.ids.add(tid)
                if self.last_id is not None and tid != self.last_id:
                    self.switches += 1
                self.last_id = tid

    def row(self):
        n = len(self.ids_per_video)
        return {"izlenen_kare_orani": self.covered / max(self.gt_frames, 1), "iz_kopmasi": self.switches,
                "drone_basina_numara": sum(self.ids_per_video) / max(n, 1), "yanlis_iz": self.false_tracks,
                "yanlis_iz_kare_basina": self.false_active / max(self.frames, 1), "drone_kare": self.gt_frames}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--videos", default="video03,video05,video13,video16,video19,video20")
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--weather", default="", help="sis | gece | yagmur | kar (boş = temiz)")
    ap.add_argument("--severity", type=int, default=2)
    ap.add_argument("--hints", action="store_true", help="takip destekli aday (Kalman izinin tahmini CNN'e verilir)")
    ap.add_argument("--set", action="append", help="aday ayarı üzerine yaz: bolum.anahtar=deger")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    for it in args.set or []:
        key, val = it.split("=", 1)
        *path, last = key.split(".")
        d = cfg
        for k in path:
            d = d[k]
        d[last] = yaml.safe_load(val)
    det = Detector(cfg, args.run, "opencv", "cpu", 4, 0.5, 0.5, 0.75)
    meters = {"kalmansiz": Meter(), "kalman": Meter()}
    for vi, v in enumerate(args.videos.split(",")):
        det.reset()
        tf = TemporalFilter(5, 3)
        trackers = {"kalmansiz": Tracker(kalman=False), "kalman": Tracker(kalman=True)}
        sim = WeatherSim(args.weather, args.severity, seed=vi) if args.weather else None
        for i, (p, gts) in enumerate(dut_tracking(v)):
            if args.max_frames and i >= args.max_frames:
                break
            frame = cv2.imread(str(p))
            if sim:
                frame = sim(frame)
            dets, _, _ = det(frame, trackers["kalman"].hints() if args.hints else None)
            raw = [(d.box, d.prob) for d in dets]
            conf = {tuple(b) for b, _ in tf(raw)}
            for k, trk in trackers.items():
                trk.update(raw, conf, i)
                meters[k].update(trk, gts)
        for m in meters.values():
            m.end_video()
        print(v, {k: round(m.covered / max(m.gt_frames, 1), 3) for k, m in meters.items()}, flush=True)

    rows = {k: m.row() for k, m in meters.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}.json").write_text(json.dumps({"run": Path(args.run).name, "config": Path(args.config).name,
                                                      "hava": args.weather or "temiz", "siddet": args.severity,
                                                      "videolar": args.videos, "sonuc": rows},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# İz takibi: {args.tag} ({Path(args.run).name}, hava: {args.weather or 'temiz'})", "",
             "| Takipçi | İzlenen kare oranı | İz kopması | Drone başına numara | Yanlış iz | Yanlış iz / kare |",
             "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        lines.append(f"| {k} | {r['izlenen_kare_orani']:.3f} | {r['iz_kopmasi']} | {r['drone_basina_numara']:.2f} | "
                     f"{r['yanlis_iz']} | {r['yanlis_iz_kare_basina']:.3f} |")
    (OUT / f"{args.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
