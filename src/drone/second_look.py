"""Yakından ikinci bakış: izlenen drone bir karede bulunamazsa, beklendiği yerin çevresi kesilip büyütülerek YOLO'ya
yeniden sorulur. Yer tahmininden farkı: ancak kırpıntıda drone gerçekten görülürse kutu eklenir.

Ayar verisinde kaçırılan karelerin üçte ikisinde drone son 10 kare içinde bulunmuştu (kısa kopmalar). Tek görüntülerde
ve hiç bulunmamış bir drone'da etkisi yoktur.
"""
import math

from drone.tracking import Tracker, center


class SecondLook:
    """spec: "kırpıntı:güven[:kare[:ardışık]]", ör. "480:0.35:10:25"; boş = kapalı.

    crop     : kırpıntının en küçük kenarı (piksel); büyük hedefte size_mult x kutu boyu
    conf     : kırpıntıda kabul edilen en düşük YOLO güveni
    keep     : hedef en çok bu kadar kare kayıpken aranır (Tracker.LOST_AFTER = 12 ile sınırlı)
    max_run  : tam karede hiç bulunmadan yalnız ikinci bakışla en çok bu kadar kare sürdürülür
    min_hits : izin aranmaya değer sayılması için gereken tespit sayısı
    """

    def __init__(self, detect, crop=480, conf=0.35, keep=10, max_run=25, min_hits=3, size_mult=6, max_looks=3):
        self.detect, self.crop, self.conf, self.keep, self.max_run = detect, crop, conf, keep, max_run
        self.min_hits, self.size_mult, self.max_looks = min_hits, size_mult, max_looks
        self.reset()

    @classmethod
    def from_spec(cls, spec, detect, **kw):
        if not spec:
            return None
        p = spec.split(":")
        for name, typ, v in zip(("crop", "conf", "keep", "max_run"), (int, float, int, int), p):
            kw[name] = typ(v)
        return cls(detect, **kw)

    def reset(self):
        self.tracker, self.t = Tracker(kalman=True), 0
        self.looks = self.found = 0

    def _window(self, cx, cy, size, W, H):
        side = int(min(max(self.crop, self.size_mult * size), W, H))
        x0 = int(min(max(cx - side / 2, 0), W - side))
        y0 = int(min(max(cy - side / 2, 0), H - side))
        return x0, y0, side

    def __call__(self, frame, fused, before=None):
        """fused: [(kutu, puan, kaynak)] -> aynı liste + bulunanlar (kaynak "yakin").

        before: süzgeçlerden (sabit nesne, gece, sürü) önceki tespitler. Oradaki bir nesne kayıp değildir, süzgeç onu
        bilerek atmıştır; ikinci bakış geri getirmez (test videosu 16: eklenen 91 yanlış alarmın hepsi böyleydi)."""
        H, W = frame.shape[:2]
        found = []
        known = [*fused, *(before or [])]
        lost = [tr for tr in self.tracker.tracks
                if tr.hits >= self.min_hits and tr.misses < self.keep and tr.run < self.max_run]
        for tr in sorted(lost, key=lambda tr: -tr.hits)[:self.max_looks]:
            cx, cy = tr.future(1)
            size = max(tr.box[2], tr.box[3])
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            r = max(20.0, 1.5 * size)
            if any(math.dist((cx, cy), center(b)) <= r for b, *_ in known + found):
                continue
            x0, y0, side = self._window(cx, cy, size, W, H)
            self.looks += 1
            gate = max(40.0, 2.5 * size) + 3.0 * tr.kf.pos_std
            best = None
            for b, s in self.detect(frame, x0, y0, side):
                if (s >= self.conf and (best is None or s > best[1]) and math.dist((cx, cy), center(b)) <= gate
                        and 0.4 <= max(b[2], b[3]) / max(size, 1) <= 2.5):
                    best = (b, s, "yakin")
            if best is not None:
                found.append(best)
                self.found += 1
        out = list(fused) + found
        self.t += 1
        self.tracker.update([(b, s) for b, s, _ in out], set(), self.t)
        new = {tuple(b) for b, _, _ in found}
        for tr in self.tracker.tracks:
            if not hasattr(tr, "hits"):
                tr.hits = tr.run = 0
            if tr.misses == 0:
                if tuple(tr.box) in new:
                    tr.run += 1
                else:
                    tr.hits, tr.run = tr.hits + 1, 0
        return out


def yolo_look(yolo, imgsz=640):
    """YoloDetector -> SecondLook.detect: kırpıntıyı aynı modelle, imgsz girişe büyüterek tarar."""
    det = getattr(yolo, "default", yolo)

    def detect(frame, x0, y0, side):
        with det.lock:
            r = det.model.predict(frame[y0:y0 + side, x0:x0 + side], imgsz=imgsz, conf=0.1, device=det.device,
                                  verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                          r.boxes.conf.cpu().numpy()):
            if int(c) == det.drone_cls:
                out.append(((int(x1) + x0, int(y1) + y0, int(x2 - x1), int(y2 - y1)), float(s)))
        return out
    return detect
