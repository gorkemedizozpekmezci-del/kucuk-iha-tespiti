"""Çok hedefli iz takibi: onaylanan tespitlere kalıcı numara, isteğe bağlı Kalman filtresi (sabit hız modeli).

Eşleştirme: her izin (Kalman açıksa tahmin edilen) merkezi ile tespit merkezleri arasındaki uzaklık; kapı içindeki
çiftler en yakından başlayarak açgözlü eşleştirilir. Eşleşmeyen tespit yeni iz açar; LOST_AFTER kare görülmeyen
iz silinir. Numara (HEDEF-n) yalnız zamansal doğrulamadan geçen ize verilir, kısa ömürlü yanlış alarmlar numara
tüketmez.

Kalman filtresi (Kalman, 1960), kare başına:
  durum   x = [cx, cy, vx, vy]ᵀ (piksel, piksel/kare)
  geçiş   F = [[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]]   (sabit hız)
  ölçüm   z = [cx, cy]ᵀ,  H = [[1,0,0,0],[0,1,0,0]]
  tahmin  x ← F x,  P ← F P Fᵀ + Q          (Q: ivme gürültüsü, beyaz ivme modeli)
  düzelt  K = P Hᵀ (H P Hᵀ + R)⁻¹,  x ← x + K (z − H x),  P ← (I − K H) P
Faydası: drone birkaç karede bulunamazsa iz tahmin edilen konumda sürer ("tahmin"), eşleştirme kapısı tahmin edilen
konuma ve belirsizliğe göre kurulur (hızlı hedefte iz kopmaz), hız ve yön verilir.
"""
import math
from collections import deque

import numpy as np

LOST_AFTER = 12     # bu kadar kare görülmeyen iz silinir
ACTIVE_WITHIN = 5   # son bu kadar karede görülen onaylı iz "aktif" sayılır

_F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
_H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)


def center(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


class Kalman:
    """2B sabit hız Kalman filtresi (numpy, açık formüllerle)."""

    def __init__(self, cx, cy, size, accel_std=2.0):
        self.x = np.array([cx, cy, 0.0, 0.0])
        r = max(2.0, 0.15 * size)                       # ölçüm (tespit merkezi) belirsizliği, piksel
        self.R = np.eye(2) * r * r
        self.P = np.diag([r * r, r * r, (0.5 * size) ** 2 + 25, (0.5 * size) ** 2 + 25])  # hız başta bilinmiyor
        q = accel_std ** 2                              # beyaz ivme modeli: G = [1/2, 1/2, 1, 1]
        G = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1]])
        self.Q = G @ G.T * q

    def predict(self):
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + self.Q
        return self.x[:2]

    def update(self, cx, cy):
        z = np.array([cx, cy])
        S = _H @ self.P @ _H.T + self.R
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - _H @ self.x)
        self.P = (np.eye(4) - K @ _H) @ self.P

    @property
    def pos_std(self):
        return float(math.sqrt(max(self.P[0, 0], self.P[1, 1])))


class Track:
    def __init__(self, box, prob, t, kalman=False):
        self.box, self.prob, self.max_prob = tuple(box), prob, prob
        self.first_t = self.last_t = t
        self.misses = 0
        self.trail = deque([center(box)], maxlen=60)
        self.id = None          # zamansal doğrulamadan geçince verilir
        self.confirmed_now = False
        self.kf = Kalman(*center(box), max(box[2], box[3])) if kalman else None

    @property
    def duration(self):
        return self.last_t - self.first_t

    @property
    def predicted(self):
        """Bu karede görülmediyse kutu tahmin edilen konumda ("tahmin" durumu)."""
        return self.misses > 0 and self.kf is not None

    def velocity(self):
        """(vx, vy) piksel / kare; Kalman yoksa son iki konumdan."""
        if self.kf is not None:
            return float(self.kf.x[2]), float(self.kf.x[3])
        if len(self.trail) >= 2:
            (x0, y0), (x1, y1) = self.trail[-2], self.trail[-1]
            return x1 - x0, y1 - y0
        return 0.0, 0.0

    def speed_heading(self, fps):
        """Hız (piksel / sn) ve yön (derece; 0 = yukarı, saat yönünde: 90 = sağa)."""
        vx, vy = self.velocity()
        return math.hypot(vx, vy) * fps, (math.degrees(math.atan2(vx, -vy)) + 360) % 360

    def future(self, frames):
        """Sabit hız varsayımıyla `frames` kare sonraki merkez (tahmini rota için)."""
        cx, cy = center(self.box)
        vx, vy = self.velocity()
        return cx + vx * frames, cy + vy * frames


class Tracker:
    """Merkez uzaklığına göre açgözlü eşleştirme; isteğe bağlı Kalman tahmini."""

    def __init__(self, kalman=True):
        self.kalman = kalman
        self.tracks, self.next_id = [], 1

    def reset(self):
        self.tracks, self.next_id = [], 1

    def _confirm(self, tr, events):
        if tr.confirmed_now and tr.id is None:
            tr.id = self.next_id
            self.next_id += 1
            events.append(("onay", tr))

    def update(self, dets, conf_set, t):
        """dets: [(kutu, olasılık)], conf_set: zamansal doğrulamadan geçen kutular. Olay listesi döndürür."""
        events = []
        if self.kalman:  # 1) tahmin: her iz bu karede nerede olmalı
            for tr in self.tracks:
                cx, cy = tr.kf.predict()
                w, h = tr.box[2], tr.box[3]
                tr.box = (cx - w / 2, cy - h / 2, w, h)
        pairs = []
        for ti, tr in enumerate(self.tracks):  # 2) eşleştirme kapısı
            tx, ty = center(tr.box)
            gate = max(40.0, 2.5 * max(tr.box[2], tr.box[3]))
            if tr.kf is not None:
                gate += 3.0 * tr.kf.pos_std  # belirsizlik büyüdükçe kapı genişler
            for di, (b, _) in enumerate(dets):
                cx, cy = center(b)
                d = math.hypot(cx - tx, cy - ty)
                if d <= gate:
                    pairs.append((d, ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs):  # 3) düzeltme
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr, (b, p) = self.tracks[ti], dets[di]
            if tr.kf is not None:
                tr.kf.update(*center(b))
            tr.box, tr.prob, tr.max_prob, tr.last_t, tr.misses = tuple(b), p, max(tr.max_prob, p), t, 0
            tr.trail.append(center(b))
            tr.confirmed_now = tuple(b) in conf_set
            self._confirm(tr, events)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.misses += 1
                tr.confirmed_now = False
                if tr.kf is not None and tr.id is not None:
                    tr.trail.append(center(tr.box))  # tahmin edilen konum
        for di, (b, p) in enumerate(dets):
            if di not in used_d:
                tr = Track(b, p, t, self.kalman)
                tr.confirmed_now = tuple(b) in conf_set
                self._confirm(tr, events)
                self.tracks.append(tr)
        for tr in [tr for tr in self.tracks if tr.misses > LOST_AFTER]:
            self.tracks.remove(tr)
            if tr.id is not None:
                events.append(("kayip", tr))
        return events

    def hints(self):
        """Takip destekli aday: aktif onaylı izlerin bir sonraki kare için tahmin edilen kutuları."""
        out = []
        for tr in self.active():
            cx, cy = tr.future(1)
            w, h = tr.box[2], tr.box[3]
            out.append((cx - w / 2, cy - h / 2, w, h))
        return out

    def active(self):
        return [tr for tr in self.tracks if tr.id is not None and tr.misses <= ACTIVE_WITHIN]

    def tentative(self):
        return [tr for tr in self.tracks if tr.id is None and tr.misses == 0]
