"""Aday bölge üretimi.

İki kaynak vardır:
  1. Tek kare (top-hat / black-hat, Ders 11): gökyüzünden belirgin biçimde koyu
     ya da parlak küçük lekeleri bulur. Kamera hareketinden etkilenmez.
  2. Hareket (ardışık kare farkı): sabit kamerada hareket eden nesneleri bulur.

Her iki kaynak da aynı adımlardan geçer:
  yanıt haritası -> eşikleme (Ders 10) -> açma/kapama (Ders 11)
  -> bağlı bileşenler -> alan/oran filtresi -> NMS
"""
from dataclasses import dataclass
from itertools import islice

import cv2
import numpy as np

from .boxes import iou, nms_iter
from .camera_motion import CameraMotion
from .parallel import pool
from .preprocess import preprocess
from .visibility import Visibility


@dataclass
class Candidate:
    box: tuple          # (x, y, w, h), işlenmiş görüntü koordinatlarında
    score: float        # bileşendeki en yüksek yanıt değeri
    source: str         # "tophat" veya "motion"


# ---------------------------------------------------------------- yanıt haritaları

def tophat_response(gray, se_size=15, polarity="both"):
    """Yapısal elemandan küçük koyu/parlak ayrıntıları öne çıkar.

    black-hat = kapama(A) - A  -> açık zeminde koyu küçük nesneler (gökyüzünde drone)
    top-hat   = A - açma(A)    -> koyu zeminde parlak küçük nesneler

    `se_size` bir liste ise her boyut için yanıt hesaplanır ve piksel bazında
    en büyüğü alınır (çok ölçekli top-hat): küçük SE küçük drone'ları, büyük SE
    yakındaki büyük drone'ları parçalamadan yakalar.
    """
    sizes = se_size if isinstance(se_size, (list, tuple)) else [se_size]
    out = None
    for s in sizes:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
        if polarity == "dark":
            r = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)
        elif polarity == "bright":
            r = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se)
        else:
            r = cv2.max(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se),
                        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se))
        out = r if out is None else cv2.max(out, r)
    return out


def sky_mask(gray, density_ksize=31, close_ksize=41, open_ksize=15, use_brightness=True):
    """Düz (dokusuz) ve parlak gökyüzü bölgelerini bul. 255 = gökyüzü.

    1. Sobel ile gradyan büyüklüğü (Ders 9)
    2. Büyük ortalama filtre ile kenar yoğunluğu haritası (Ders 7-8)
    3. Log dönüşümü (Ders 5): ufuk çizgisindeki çok güçlü kenarlar histogramı
       ele geçirmesin, ağaç dokusu ile düz gökyüzü ayrışsın
    4. Otsu ile düşük/yüksek yoğunluk ayrımı (Ders 10)
    5. İsteğe bağlı: parlaklıkta da Otsu; gökyüzü = dokusuz VE parlak
    6. Açma: ağaçların arasındaki küçük boşlukları sil;
       kapama: gökyüzündeki drone'un açtığı küçük deliği kapat (Ders 11)
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    dens = np.log1p(cv2.blur(mag, (density_ksize, density_ksize)))
    dens = cv2.normalize(dens, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(dens, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if use_brightness:
        _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.bitwise_and(mask, bright)
    if open_ksize > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize)))
    if close_ksize > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize)))
    return mask


def ring_ratio(mask, box, pad=1.0):
    """Kutunun çevresindeki halkada maskenin (gökyüzünün) kapladığı oran."""
    x, y, w, h = box
    H, W = mask.shape
    px, py = int(w * pad) + 2, int(h * pad) + 2
    x0, y0, x1, y1 = max(x - px, 0), max(y - py, 0), min(x + w + px, W), min(y + h + py, H)
    outer = mask[y0:y1, x0:x1]
    total = outer.size - w * h
    if total <= 0:
        return 0.0
    inner = mask[y:y + h, x:x + w]
    return float((np.count_nonzero(outer) - np.count_nonzero(inner)) / total)


def align_to(prev_gray, curr_gray, max_features=1000):
    """Önceki kareyi ORB öznitelikleri + RANSAC homografi ile mevcut kareye hizala.

    Kamera hareketini telafi etmek için kullanılır. Bu adım ders kapsamının
    dışındadır; hareketli kamera videoları için isteğe bağlı bir ektir.
    Hizalama başarısız olursa None döner.
    """
    orb = cv2.ORB_create(max_features)
    k1, d1 = orb.detectAndCompute(prev_gray, None)
    k2, d2 = orb.detectAndCompute(curr_gray, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 10:
        return None
    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None
    h, w = curr_gray.shape
    return cv2.warpPerspective(prev_gray, H, (w, h), borderMode=cv2.BORDER_REPLICATE)


def motion_response(prev_gray, curr_gray, compensate=False):
    """Ardışık iki kare arasındaki mutlak fark."""
    if compensate:
        aligned = align_to(prev_gray, curr_gray)
        if aligned is not None:
            prev_gray = aligned
    return cv2.absdiff(curr_gray, prev_gray)


# ---------------------------------------------------------------- eşikleme ve temizlik

def binarize(resp, mode="sigma", sigma_k=5.0, fixed_value=25, stats_mask=None):
    """Yanıt haritasını ikili maskeye çevir (Ders 10).

    sigma: eşik = ortalama + k*std. Yanıt haritalarında piksellerin çoğu sıfıra
           yakın olduğundan histogram iki tepeli değildir; bu durumda Otsu
           kararsızlaşabilir, sigma kuralı daha tutarlıdır.
    otsu : Otsu eşiği (karşılaştırma için).
    fixed: sabit eşik.
    stats_mask verilirse ortalama/std yalnız bu bölgeden (gökyüzü) hesaplanır;
    ağaç dokusu std'yi şişirip soluk drone'u eşiğin altında bırakmaz.
    """
    if mode == "otsu":
        _, mask = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask
    if mode == "fixed":
        t = fixed_value
    else:
        if stats_mask is not None and cv2.countNonZero(stats_mask) > 0.05 * stats_mask.size:
            mean, std = cv2.meanStdDev(resp, mask=stats_mask)
        else:
            mean, std = cv2.meanStdDev(resp)
        t = max(float(mean[0, 0] + sigma_k * std[0, 0]), 1.0)
    _, mask = cv2.threshold(resp, t, 255, cv2.THRESH_BINARY)
    return mask


def clean_mask(mask, open_ksize=3, close_ksize=5):
    """Açma ile tek piksellik gürültüyü sil, kapama ile parçaları birleştir (Ders 11)."""
    if open_ksize and open_ksize > 1:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
    if close_ksize and close_ksize > 1:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
    return mask


def components_to_candidates(mask, resp, source, fcfg):
    """Bağlı bileşenleri bul, alan ve en-boy oranına göre filtrele.

    max_area bileşenin piksel sayısına bakar. Ağır yağmurda birbirine değen yağmur çizgileri az pikselli ama bütün kareye
    yayılan tek bir ağ oluşturur; bu ağ piksel sınırını da en-boy sınırını da geçiyordu, CNN de karenin tamamından alınan
    kırpıntıya sık sık drone diyordu (masaüstü yağmur-3 videosunda 26 onaylı yanlış alarmın hepsi). `max_box_frac`
    verilirse bileşen kutusunun alanı karenin bu oranını aşamaz (yok = sınır yok)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    box_max = fcfg.get("max_box_frac")
    box_max = None if box_max is None else box_max * mask.shape[0] * mask.shape[1]
    ws, hs, areas = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    ok = (areas >= fcfg["min_area"]) & (areas <= fcfg["max_area"])
    if box_max is not None:
        ok &= ws * hs <= box_max
    ok &= np.maximum(ws, hs) / np.maximum(np.minimum(ws, hs), 1) <= fcfg["max_aspect"]
    ok[0] = False  # 0 = arka plan
    for i in np.flatnonzero(ok):
        x, y, w, h, _ = stats[i]
        score = float(resp[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i].max())
        out.append(Candidate((int(x), int(y), int(w), int(h)), score, source))
    return out


# ---------------------------------------------------------------- ana sınıf

class CandidateGenerator:
    """Kare kare çağrılır; hareket kaynağı için bir önceki kareyi hatırlar."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.prev_gray = None
        self.debug = {}
        ecfg = cfg.get("enhance", {})
        self.vis = Visibility(ecfg) if ecfg.get("enabled") else None
        self.condition = "normal"
        self.bg = None  # kayan ortalama arka plan (motion.method: bg / both)
        mcfg = cfg.get("motion", {})
        # kamera hareketi algılama (src/drone/camera_motion.py): hareket ederken kare farkı adayları kapatılır
        self.cam = CameraMotion(threshold=mcfg.get("camera_threshold", 0.15)) if mcfg.get("camera_check") else None
        self.cam_moving = False

    def reset(self):
        self.prev_gray = None
        self.bg = None
        self.condition = "normal"
        if self.vis is not None:
            self.vis.reset()
        if self.cam is not None:
            self.cam.reset()
        self.cam_moving = False

    def _from_response(self, resp, tcfg, source, sky, factor=1, tag=None):
        """Yanıt -> eşik -> morfoloji -> bileşenler. `factor`: piramit seviyesinin ölçeği."""
        mask = binarize(resp, tcfg["threshold"], tcfg["sigma_k"], tcfg["fixed_value"], stats_mask=sky)
        mask = clean_mask(mask, self.cfg["morphology"]["open_ksize"], self.cfg["morphology"]["close_ksize"])
        tag = tag or source
        self.debug[f"{tag}_resp"] = resp
        self.debug[f"{tag}_mask"] = mask
        cands = components_to_candidates(mask, resp, source, self.cfg["filter"])
        if sky is not None and (source != "motion" or self.cfg["motion"].get("sky_weight", True)):
            # gökyüzüyle çevrili adaylar öne geçsin: skor = tepe yanıt * ağırlık
            floor = self.cfg["sky"]["non_sky_weight"]
            for c in cands:
                c.score *= floor + (1 - floor) * ring_ratio(sky, c.box)
        if factor != 1:
            for c in cands:
                c.box = tuple(int(v * factor) for v in c.box)
        return cands

    def _sky(self, gray, scfg):
        """Gökyüzü maskesini hız için küçültülmüş görüntüde hesapla, tam boyuta geri büyüt."""
        f = scfg.get("work_scale", 0.25)
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        odd = lambda k: max(1, int(round(k * f)) | 1)  # noqa: E731  (tek sayı çekirdek)
        m = sky_mask(small, odd(scfg["density_ksize"]), odd(scfg["close_ksize"]), odd(scfg["open_ksize"]),
                     scfg.get("use_brightness", True))
        return cv2.resize(m, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)

    def __call__(self, frame):
        """Aday listesi ve ölçek döndürür (kutular işlenmiş görüntü koordinatlarındadır)."""
        gray, scale = preprocess(frame, self.cfg["preprocess"])
        # kamera hareketi ham (uyarlanmamış) kareyle, ayrı iş parçacığında; sonucu hareket adaylarından önce beklenir
        cam_job = pool().submit(self.cam.update, gray) if self.cam is not None else None
        polarity = self.cfg["tophat"]["polarity"]
        if self.vis is not None:  # kötü hava / düşük ışık uyarlaması
            gray, self.condition = self.vis(gray, frame)
            if self.condition == "yagis":
                polarity = "dark"  # kar taneleri / yağmur parlak; gökyüzündeki drone koyu
        self.debug = {"gray": gray}
        cands = []
        scfg = self.cfg.get("sky", {"enabled": False})
        sky = None
        if scfg["enabled"]:
            sky = self._sky(gray, scfg)
            self.debug["sky"] = sky

        tcfg = self.cfg["tophat"]
        if tcfg["enabled"]:
            # görüntü piramidi: her seviyede görüntü yarıya iner, SE aynı kalır;
            # böylece seviye k, yaklaşık 2^k kat büyük nesneleri yakalar.
            g, s = gray, sky
            for level in range(tcfg.get("levels", 1)):
                if level > 0:
                    g = cv2.pyrDown(g)
                    if s is not None:
                        s = cv2.resize(s, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
                resp = tophat_response(g, tcfg["se_size"], polarity)
                cands += self._from_response(resp, tcfg, "tophat", s, factor=2 ** level, tag=f"tophat{level}")

        if cam_job is not None:
            self.cam_moving = cam_job.result()
        mcfg = self.cfg["motion"]
        if (mcfg["enabled"] and self.prev_gray is not None and self.prev_gray.shape == gray.shape
                and not self.cam_moving):  # kamera hareket ederken kare farkı her yerde büyük: yalnız top-hat
            resp = motion_response(self.prev_gray, gray, mcfg["compensate"])
            method = mcfg.get("method", "diff")
            if method in ("bg", "both"):
                bg_resp = self._background(gray, resp, mcfg)
                resp = bg_resp if method == "bg" else cv2.max(resp, bg_resp)
            cands += self._from_response(resp, mcfg, "motion", sky)
        self.prev_gray = gray

        if cands:
            cands = self._select(cands)
        return cands, scale

    def _select(self, cands):
        """NMS + kota. filter.motion_quota > 0 ise kotanın o kadarı hareket adaylarına ayrılır: bina / ağaç önünde
        hareket eden drone, puanı yüksek bina kenarlarıyla aynı kota için yarışmaz."""
        fcfg = self.cfg["filter"]
        thr, cap, mq = fcfg["nms_iou"], fcfg["max_candidates"], fcfg.get("motion_quota", 0)

        def ranked(cs):  # tembel: kota dolunca kalan adaylar için örtüşme hesaplanmaz
            return (cs[i] for i in nms_iter([c.box for c in cs], np.array([c.score for c in cs]), thr)) if cs else ()

        if not mq:
            return list(islice(ranked(cands), cap))
        mot = list(islice(ranked([c for c in cands if c.source == "motion"]), mq))
        sel = list(mot)
        for c in ranked([c for c in cands if c.source != "motion"]):
            if len(sel) >= cap:
                break
            if all(iou(c.box, m.box) <= thr for m in mot):
                sel.append(c)
        return sel

    def _background(self, gray, diff, mcfg):
        """Kayan ortalama arka plan: B <- (1 - a) B + a I ; yanıt = |I - B|.

        Sabit kamerada bina / ağaç gibi durağan yapılar arka plana karışır ve yanıttan tamamen silinir; yavaş hareket
        eden drone da (iki kare farkında neredeyse kaybolan) belirgin kalır. Kamera hareket edince (iki kare farkının
        ortalaması motion.bg_reset_diff'i aşınca) arka plan mevcut kareyle yeniden başlatılır.
        """
        if self.bg is None or self.bg.shape != gray.shape or float(diff.mean()) > mcfg.get("bg_reset_diff", 6.0):
            self.bg = gray.astype(np.float32)
        resp = cv2.absdiff(gray, cv2.convertScaleAbs(self.bg))
        cv2.accumulateWeighted(gray, self.bg, mcfg.get("bg_alpha", 0.05))
        self.debug["bg"] = self.bg
        return resp
