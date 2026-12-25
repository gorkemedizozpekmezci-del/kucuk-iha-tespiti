"""Kare içi eş zamanlı işler için ortak iş parçacığı havuzu.

OpenCV ve PyTorch çağrıları hesap sırasında Python kilidini (GIL) bıraktığı için bağımsız adımlar (kamera hareketi,
kırpıntılar, YOLO) gerçekten aynı anda çalışır. Sonuç sıraya bağlı değildir: her adım yalnız kendi girdisini okur.
"""
from concurrent.futures import ThreadPoolExecutor

_pool = None


def pool():
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(4, thread_name_prefix="drone")
    return _pool
