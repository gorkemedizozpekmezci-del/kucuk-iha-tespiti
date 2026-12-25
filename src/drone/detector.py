"""Uçtan uca dedektör: aday üretimi (klasik) + kırpıntı + hafif CNN.

Çıkarım arka uçları:
  torch  : PyTorch (CPU ya da GPU)
  opencv : OpenCV DNN modülü, ONNX modelinden (ek kütüphane gerektirmez)
  ort    : ONNX Runtime (CPU)
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .boxes import iou, scale_box
from .candidates import CandidateGenerator
from .crops import crop_patch
from .model import DroneNet
from .parallel import pool


@dataclass
class Detection:
    box: tuple      # (x, y, w, h) orijinal kare koordinatlarında
    prob: float     # drone olasılığı
    source: str     # adayı üreten kaynak: tophat / motion / iz
    probs: tuple = ()  # tüm sınıfların olasılıkları (Classifier.classes sırasıyla), ör. (drone, kuş, arka plan)


def load_checkpoint(run_dir, device="cpu"):
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    mcfg = ck["cfg"]["model"]
    m = DroneNet(len(ck["classes"]), tuple(mcfg["widths"]), mcfg["dropout"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck["classes"]


def export_onnx(run_dir):
    """best.pt -> model.onnx (yığın boyutu değişken). Zaten varsa yeniden üretmez."""
    run_dir = Path(run_dir)
    path = run_dir / "model.onnx"
    if path.exists() and path.stat().st_mtime > (run_dir / "best.pt").stat().st_mtime:
        return path
    model, _ = load_checkpoint(run_dir)
    x = torch.zeros(1, 3, 64, 64)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    return path


def to_blob(crops):
    """BGR uint8 kırpıntılar -> NCHW float32, RGB, [-1, 1] (eğitimdeki normalizasyonla aynı)."""
    return cv2.dnn.blobFromImages(crops, scalefactor=1 / 127.5, size=(64, 64),
                                  mean=(127.5, 127.5, 127.5), swapRB=True, crop=False)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Classifier:
    def __init__(self, run_dir, backend="torch", device="cpu", threads=None):
        self.backend = backend
        _, self.classes = load_checkpoint(run_dir)
        if backend == "torch":
            if threads:
                torch.set_num_threads(threads)
            self.device = device
            self.model, _ = load_checkpoint(run_dir, device)
        elif backend == "opencv":
            self.net = cv2.dnn.readNetFromONNX(str(export_onnx(run_dir)))
            if threads:
                cv2.setNumThreads(threads)
        elif backend == "ort":
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = threads
            self.sess = ort.InferenceSession(str(export_onnx(run_dir)), so, providers=["CPUExecutionProvider"])
        else:
            raise ValueError(backend)
        # kalibrasyon (scripts/calibration.py): drone olasılığı için izotonik eşleme; yalnız gösterim içindir,
        # tespit eşikleri ham olasılığa uygulanır
        self.iso = None
        cal = Path(run_dir) / "calibration.json"
        if cal.exists():
            iso = json.loads(cal.read_text(encoding="utf-8")).get("drone_isotonic")
            if iso:
                self.iso = (np.array(iso["x"]), np.array(iso["y"]))

    def calibrated(self, probs):
        """Ham sınıf olasılıkları -> kalibre olasılıklar (toplam 1). Drone izotonik eşlemeyle düzeltilir, kalan
        olasılık diğer sınıflara ham oranlarıyla dağıtılır. Kalibrasyon dosyası yoksa ham değerler döner."""
        p = np.asarray(probs, dtype=float)
        if self.iso is None or len(p) == 0:
            return p
        di = self.classes.index("drone")
        pd = float(np.interp(p[di], *self.iso))
        rest = np.delete(p, di)
        rest = rest / rest.sum() * (1 - pd) if rest.sum() > 0 else np.full(len(rest), (1 - pd) / max(len(rest), 1))
        return np.insert(rest, di, pd)

    def __call__(self, blob):
        """blob: NCHW float32 -> sınıf olasılıkları (N, K)"""
        if len(blob) == 0:
            return np.zeros((0, len(self.classes)), np.float32)
        if self.backend == "torch":
            with torch.no_grad():
                logits = self.model(torch.from_numpy(blob).to(self.device)).cpu().numpy()
        elif self.backend == "opencv":
            self.net.setInput(blob)
            logits = self.net.forward()
        else:
            logits = self.sess.run(None, {"input": blob})[0]
        return softmax(logits)


def _part_inside(a, b, min_side=0.0, frac=0.5):
    """Küçük kutu büyüğün bir parçası mı: alanının en az `frac` kadarı büyük kutunun içinde ve kısa kenarı en az
    `min_side` (kutular x, y, w, h). Kısa kenarı daha küçük kutu "küçük hedef" sayılır, parça sayılmaz."""
    if a[2] * a[3] > b[2] * b[3]:
        a, b = b, a
    if min(a[2], a[3]) < min_side:
        return False
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return iw > 0 and ih > 0 and iw * ih >= frac * a[2] * a[3]


def _overlaps(a, b):
    """İki (x, y, w, h) kutusu kesişiyor mu."""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def merge_detections(dets, pad=0.5, max_area_ratio=None, min_part=0.0):
    """Birbirine yakın drone tespitlerini tek kutuda birleştir.

    Büyük (yakın) bir drone'da aday üretici pervane, gövde gibi parçaları ayrı
    ayrı bulur; sınıflandırıcı hepsine drone der. Her kutu her yönden `pad`
    oranında genişletilir; genişletilmiş kutuları kesişen tespitler aynı gruba
    girer (birleşim-bul), grubun kutusu üyelerinin birleşimi, olasılığı en
    yükseğidir. Kutu düzeyinde morfolojik kapamaya benzer.

    max_area_ratio: verilirse alanları bu orandan çok farklı iki kutu birleşmez. Yoksa drone'un yanındaki ya da
    üstündeki büyük bir yanlış kutu (bulut, sis bölgesi, bina parçası) küçük drone'u yutar ve birleşik kutu drone'la
    eşleşmez; düşük çözünürlüklü kamerada ve siste sık görüldü. İstisna: küçük kutu büyüğün içindeyse ve kısa kenarı
    en az `min_part` ise (yakın drone'un pervanesi, gövde parçası) yine birleşir; daha küçüğü uzak drone olabilir.
    """
    n = len(dets)
    if n < 2:
        return dets
    exp = []
    for d in dets:
        x, y, w, h = d.box
        px, py = w * pad, h * pad
        exp.append((x - px, y - py, x + w + px, y + h + py))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = exp[i], exp[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                if max_area_ratio is not None:
                    ai = max(dets[i].box[2] * dets[i].box[3], 1)
                    aj = max(dets[j].box[2] * dets[j].box[3], 1)
                    if max(ai, aj) / min(ai, aj) > max_area_ratio and not _part_inside(dets[i].box, dets[j].box, min_part):
                        continue
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(dets[i])
    out = []
    for g in groups.values():
        x0 = min(d.box[0] for d in g)
        y0 = min(d.box[1] for d in g)
        x1 = max(d.box[0] + d.box[2] for d in g)
        y1 = max(d.box[1] + d.box[3] for d in g)
        best = max(g, key=lambda d: d.prob)
        out.append(Detection((x0, y0, x1 - x0, y1 - y0), best.prob, best.source, best.probs))
    return out


def motion_ratio(diff, box, pad=1.0):
    """Kutu içindeki kare farkı ortalamasının çevresindeki halkadaki ortalamaya oranı: m_iç / (m_halka + 1).

    Hareket eden bir drone kutunun içinde büyük fark üretir, çevresi (gökyüzü) durgundur: oran büyük.
    Sabit bir dal ucu ya da bina kenarı farkta hiç görünmez; rüzgârda sallanan yapraklar içte ve
    çevrede benzer fark üretir: oran küçük. Kamera hareketi tüm kareyi etkilediği için oran onu da
    kısmen dengeler.
    """
    x, y, w, h = box
    H, W = diff.shape
    px, py = int(w * pad) + 2, int(h * pad) + 2
    ix0, iy0, ix1, iy1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    ox0, oy0, ox1, oy1 = max(x - px, 0), max(y - py, 0), min(x + w + px, W), min(y + h + py, H)
    inner = diff[iy0:iy1, ix0:ix1]
    outer = diff[oy0:oy1, ox0:ox1]
    if inner.size == 0:
        return 0.0
    s_in = float(inner.sum())
    n_ring = outer.size - inner.size
    m_ring = (float(outer.sum()) - s_in) / n_ring if n_ring > 0 else 0.0
    return (s_in / inner.size) / (m_ring + 1.0)


class Detector:
    """Kare kare çağrılır. Hareket kaynağı için önceki kareyi aday üretici hatırlar.

    motion_min: None değilse (yalnız video) drone tespiti ancak hareket oranı (bkz. motion_ratio) bu
    değerden büyükse kabul edilir; önceki kare yoksa (tek görüntü, videonun ilk karesi) koşul uygulanmaz.
    """

    def __init__(self, cand_cfg, run_dir, backend="torch", device="cpu", threads=None, threshold=0.5,
                 merge_pad=0.5, motion_min=None):
        self.cfg = cand_cfg
        self.gen = CandidateGenerator(cand_cfg)
        self.clf = Classifier(run_dir, backend, device, threads)
        self.drone_idx = self.clf.classes.index("drone")
        # koşula göre model seçimi (enhance.condition_models, ör. {gece: runs/cnn3mb_hava3}): görüş koşulu algılanınca
        # o koşul için eğitilmiş CNN kullanılır, diğer karelerde ana model. Temiz havadaki sonuç ana modelinkiyle aynı kalır.
        self.cond_clf = {}
        loaded = {}
        for cond, rd in (cand_cfg.get("enhance", {}).get("condition_models") or {}).items():
            key = str(Path(rd).resolve())
            if key not in loaded:
                loaded[key] = Classifier(rd, backend, device, threads)
                if loaded[key].classes != self.clf.classes:
                    raise ValueError(f"{rd}: sınıflar ana modelden farklı ({loaded[key].classes} != {self.clf.classes})")
            self.cond_clf[cond] = loaded[key]
        self.active_clf = self.clf
        self.threshold = threshold
        self.merge_pad = merge_pad  # None = birleştirme yok
        self.motion_min = motion_min
        self.timings = {}

    def reset(self):
        self.gen.reset()

    def box_activity(self, box):
        """Orijinal koordinattaki kutu için son kare farkında (hareket oranı, kutu içi ortalama fark); önceki kare yoksa None."""
        if getattr(self, "last_diff", None) is None:
            return None
        b = tuple(int(round(v * self.last_scale)) for v in box)
        x, y, w, h = b
        H, W = self.last_diff.shape
        inner = self.last_diff[max(y, 0):min(y + h, H), max(x, 0):min(x + w, W)]
        return motion_ratio(self.last_diff, b), float(inner.mean()) if inner.size else 0.0

    def __call__(self, frame, hints=None):
        """hints: takip destekli aday kutuları (orijinal koordinat), ör. onaylı izlerin Kalman tahmini. Kotaya
        sayılmaz; aday üretici drone'u (bina / ağaç önünde) kaçırsa da CNN tahmin edilen konuma bakar."""
        c = self.cfg["crop"]
        t0 = time.perf_counter()
        prev = self.gen.prev_gray
        cands, scale = self.gen(frame)
        t1 = time.perf_counter()
        boxes = [scale_box(cd.box, scale) for cd in cands]
        srcs = [cd.source for cd in cands]
        H, W = frame.shape[:2]
        for h in hints or []:
            hb = tuple(int(round(v)) for v in h)
            if hb[2] > 0 and hb[3] > 0 and 0 <= hb[0] + hb[2] / 2 < W and 0 <= hb[1] + hb[3] / 2 < H                     and all(iou(hb, b) <= 0.3 for b in boxes):
                boxes.append(hb)
                srcs.append("iz")
        src_img, cboxes = frame, boxes
        if scale > 1:  # dar kare büyütülerek işlendi (preprocess.upscale): kırpıntılar da büyütülmüş kareden alınır,
            # böylece min_size / bağlam eğitimdeki gibi 960 px genişliğe göre olur
            src_img = cv2.resize(frame, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_LINEAR)
            cboxes = [tuple(int(round(v * scale)) for v in b) for b in boxes]
        # kırpıntılar iş parçacıklarına bölünür: büyük kutuların küçültülmesi (INTER_AREA) sürenin çoğunu alıyor
        crops = list(pool().map(lambda b: crop_patch(src_img, b, c["pad_ratio"], c["min_size"], c["out_size"])[0], cboxes))
        blob = to_blob(crops) if crops else np.zeros((0, 3, 64, 64), np.float32)
        t2 = time.perf_counter()
        self.active_clf = self.cond_clf.get(self.gen.condition, self.clf) if self.gen.vis is not None else self.clf
        probs = self.active_clf(blob)
        t3 = time.perf_counter()
        self.timings = {"aday": t1 - t0, "kırpma": t2 - t1, "cnn": t3 - t2, "toplam": t3 - t0, "n_aday": len(cands)}
        # koşula bağlı eşik: ör. gece algılanınca CNN'in daha emin olması istenir (enhance.night_threshold)
        thr = self.threshold
        if self.gen.vis is not None and self.gen.condition == "gece":
            thr = max(thr, self.cfg.get("enhance", {}).get("night_threshold", thr))
        self.timings["esik"] = thr
        all_dets = [Detection(b, float(p[self.drone_idx]), src, tuple(float(v) for v in p))
                    for b, p, src in zip(boxes, probs, srcs) if p[self.drone_idx] >= self.threshold]
        dets = [d for d in all_dets if d.prob >= thr]
        # gecede eşik yükselince arada kalanlar (threshold <= p < night_threshold) ayrı tutulur: tek başına sistem
        # bunları kullanmaz; melezde yalnız yer değiştirenler alınır (src/drone/hybrid.py:NightMoverFilter)
        weak = [d for d in all_dets if d.prob < thr]
        if self.merge_pad is not None:
            # parça alt sınırı: CNN kırpıntısının en küçük boyu, işleme ölçeğinde (ör. 960 px genişlikte 24 px)
            mk = dict(max_area_ratio=self.cfg.get("merge", {}).get("max_area_ratio"), min_part=c["min_size"] / scale)
            dets = merge_detections(dets, self.merge_pad, **mk)
            weak = merge_detections(weak, self.merge_pad, **mk)
        weak = [w for w in weak if not any(_overlaps(w.box, d.box) for d in dets)]
        gray = self.gen.debug.get("gray")
        # son kare farkı (işleme ölçeğinde): melezde sabit nesne süzgeci de kullanır (box_activity)
        self.last_diff = cv2.absdiff(gray, prev) if prev is not None and prev.shape == gray.shape else None
        self.last_scale = scale
        if self.motion_min is not None and self.last_diff is not None:
            diff = self.last_diff
            moves = lambda d: motion_ratio(diff, tuple(int(round(v * scale)) for v in d.box)) >= self.motion_min  # noqa: E731
            dets = [d for d in dets if moves(d)]
            weak = [d for d in weak if moves(d)]
        else:
            # hareket bilgisi yok (ilk kare ya da hareket koşulu kapalı, ör. tek görüntü veri setleri): gece kuralı
            # hareketsiz anlamsızdır, zayıf tespit verilmez (DUT tek görüntülerinde yanlış alarmı 0,174 -> 0,195 yapıyordu)
            weak = []
        self.weak_dets = weak
        # sürü kuralı için (src/drone/hybrid.py:FlockFilter): son tespit sayısı ve drone olasılığı >= 0.5 aday sayısı
        self.timings["n_det"] = len(dets)
        self.timings["n_drone"] = int((np.asarray(probs)[:, self.drone_idx] >= 0.5).sum()) if len(boxes) else 0
        return dets, probs, boxes
