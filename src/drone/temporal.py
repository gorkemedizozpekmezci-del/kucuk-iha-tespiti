"""Zamansal doğrulama: videoda bir tespiti ancak ardışık karelerde tekrar görülürse onayla.

Bir tespit, son `n` karenin (kendi karesi dahil) en az `k` tanesinde merkezine
yakın bir tespit varsa onaylanır. Yakınlık eşiği: max(min_dist, dist_ratio x kutunun uzun kenarı).
Rüzgârda sallanan yaprak, tek karelik parlama gibi kısa ömürlü yanlış alarmları
eler; gerçek bir drone ise birçok karede aynı bölgede kalır.
"""
from collections import deque


class TemporalFilter:
    def __init__(self, n=5, k=3, dist_ratio=1.5, min_dist=20):
        self.n, self.k, self.dist_ratio, self.min_dist = n, k, dist_ratio, min_dist
        self.history = deque(maxlen=n)

    def reset(self):
        self.history.clear()

    def __call__(self, dets):
        """dets: [(box, skor), ...] -> onaylanan tespitler"""
        centers = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b, _ in dets]
        self.history.append(centers)
        out = []
        for (b, s), (cx, cy) in zip(dets, centers):
            r = max(self.min_dist, self.dist_ratio * max(b[2], b[3]))
            seen = sum(1 for frame in self.history
                       if any((x - cx) ** 2 + (y - cy) ** 2 <= r * r for x, y in frame))
            if seen >= self.k:
                out.append((b, s))
        return out
