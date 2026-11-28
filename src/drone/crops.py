"""Aday kutularından sınıflandırıcı girişi olan sabit boyutlu kırpıntılar üretme."""
import cv2

from .boxes import expand_box, iou


def crop_patch(frame, box, pad_ratio=0.5, min_size=24, out_size=64):
    """Kutuyu kare hâline getirip bağlam için genişlet, kes ve out_size x out_size'a ölçekle.

    Kırpıntı orijinal çözünürlükteki kareden alınır; böylece küçük hedefin
    ayrıntısı korunur. Küçültmede INTER_AREA, büyütmede INTER_LINEAR kullanılır.
    """
    h, w = frame.shape[:2]
    x, y, s, _ = expand_box(box, pad_ratio, min_size, w, h)
    patch = frame[y:y + s, x:x + s]
    interp = cv2.INTER_AREA if s > out_size else cv2.INTER_LINEAR
    return cv2.resize(patch, (out_size, out_size), interpolation=interp), (x, y, s, s)


def overlaps_any(box, gt_boxes, iou_thr=0.05):
    """Aday herhangi bir drone ile örtüşüyor mu? (arka plan örneği seçerken dışlamak için)

    IoU eşiğine ek olarak merkezlerden biri diğer kutunun içindeyse de örtüşüyor sayılır;
    böylece drone'un bir parçasını içeren kırpıntı arka plan diye etiketlenmez.
    """
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    for g in gt_boxes:
        if iou(box, g) > iou_thr:
            return True
        gx, gy = g[0] + g[2] / 2, g[1] + g[3] / 2
        if g[0] <= cx <= g[0] + g[2] and g[1] <= cy <= g[1] + g[3]:
            return True
        if box[0] <= gx <= box[0] + box[2] and box[1] <= gy <= box[1] + box[3]:
            return True
    return False
