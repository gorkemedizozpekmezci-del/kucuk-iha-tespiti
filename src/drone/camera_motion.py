"""Kamera hareketi algılama: iki ardışık kare arasındaki genel kayma, faz korelasyonuyla (Fourier dönüşümü).

Kare farkına dayanan adımlar (hareket adayları, hareket kotası, hareket oranı koşulu) sabit kamera varsayar: kamera
dönünce bütün sahne kayar ve her şey "hareketli" görünür. Bu modül kareyi `width` piksel genişliğe küçültür, `blur`
boyutlu ortanca süzgeçten geçirir ve Hanning penceresiyle önceki kareye faz korelasyonu uygular. Son `window` karedeki
kaymanın ortancası `threshold` pikseli (küçültülmüş ölçekte) aşarsa kamera hareket ediyor sayılır.

Ortanca süzgeç yağan kar ve yağmur tanelerini siler. Süzgeçsiz sürümde yapay kar (şiddet 3) sabit kameralı DUT
videolarının %100'ünü "hareketli" gösteriyordu, çünkü taneler bütün kare boyunca birlikte kayıyordu.

Ayarlar DUT takip videolarında seçildi (ilk 200 kare, kar / gece / yağmur benzetimi şiddet 3):
- hareketli kameralı 8 video (01–08): karelerin %85–100'ü "hareketli";
- sabit kameralı 12 video (09–20): %0. Tek istisna video11'in başındaki ~15 kare (%10–16), kamera oturana kadar.
Süre ~3 ms / kare.

Bilinen sınır: kareyi kaplayan büyük bir nesne hareket ederse, örneğin web kamerasının önündeki kişi, onun kayması
kamera kayması sanılır. Masadaki sabit web kamerasıyla çekilen oda kayıtlarında karelerin %70–100'ü "hareketli"
çıktı. Sistem bu durumda tek kare moduna geçer (kare farkı adayı yok, melezde yalnız-bizim tespit yok), yani yanlış
alarm artmaz, yalnızca kare farkının katkısı kaybolur.

Bunu düzeltmek için bir hizalama denetimi denendi: hesaplanan kaymayla hizalamak kare farkını küçültmüyorsa hareket
sayılmaz. Oda kayıtlarında tetiklenme %4–28'e indi, ama gökyüzü ağırlıklı hareketli DUT videolarında yakalama
%100'den %67–75'e düştü (pürüzsüz gökte hizalama farkı az değiştiriyor). Bu yüzden denetim eklenmedi.
"""
from collections import deque

import cv2
import numpy as np


class CameraMotion:
    def __init__(self, width=480, window=15, threshold=0.15, blur=7):
        self.width, self.threshold, self.blur = width, threshold, blur
        self.shifts = deque(maxlen=window)
        self.prev = None
        self.hann = None
        self.moving = False
        self.shift = 0.0  # son ortanca kayma (küçültülmüş ölçekte, px / kare)

    def reset(self):
        self.shifts.clear()
        self.prev = None
        self.moving = False
        self.shift = 0.0

    def update(self, gray):
        """gray: gri kare (herhangi bir boyut) -> kamera hareket ediyor mu."""
        h = max(1, int(round(gray.shape[0] * self.width / gray.shape[1])))
        g = cv2.resize(gray, (self.width, h), interpolation=cv2.INTER_AREA)
        if self.blur:
            g = cv2.medianBlur(g, self.blur)
        g = g.astype(np.float32)
        if self.prev is not None and self.prev.shape == g.shape:
            if self.hann is None or self.hann.shape != g.shape:
                self.hann = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            (dx, dy), _ = cv2.phaseCorrelate(self.prev, g, self.hann)
            self.shifts.append(float(np.hypot(dx, dy)))
            self.shift = float(np.median(self.shifts))
            self.moving = self.shift > self.threshold
        self.prev = g
        return self.moving
