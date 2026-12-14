"""Bağlı bileşen etiketleme (ders: bölge analizi).

İki geçişli algoritmanın koşu uzunluğu (run-length) sürümü:
1. Her satırdaki ardışık 1 dizileri ("koşular") NumPy ile bulunur.
2. Bir koşu, üst satırdaki bitişik koşularla birleşim-bul (union-find) yapısında birleştirilir.
3. Her kök, ilk görülme sırasına göre ardışık bir etiket alır ve koşular boyanır.
Piksel yerine koşu üzerinde döndüğü için saf Python'da da gerçek zamana yakındır.
"""

from __future__ import annotations

import numpy as np


def label(mask: np.ndarray, connectivity: int = 8) -> tuple[int, np.ndarray]:
    """`cv2.connectedComponents` eşdeğeri: (arka plan dahil etiket sayısı, etiket görüntüsü)."""
    m = mask > 0
    h, w = m.shape
    padded = np.zeros((h, w + 2), np.int8)
    padded[:, 1:-1] = m
    d = np.diff(padded, axis=1)
    rows, starts = np.nonzero(d == 1)  # koşu başlangıcı (dahil)
    _, ends = np.nonzero(d == -1)  # koşu sonu (hariç); satır-öncelikli sırada eşleşir
    n = len(rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tol = 1 if connectivity == 8 else 0  # 8 komşulukta çapraz temas da sayılır
    row_start = np.searchsorted(rows, np.arange(h + 1))
    for r in range(1, h):
        a, a_end = row_start[r - 1], row_start[r]
        for j in range(row_start[r], row_start[r + 1]):
            while a < a_end and ends[a] + tol <= starts[j]:
                a += 1  # üst koşu tamamen solda kaldı; sonraki koşular için de solda
            k = a
            while k < a_end and starts[k] < ends[j] + tol:
                ri, rk = find(j), find(k)
                if ri != rk:
                    parent[max(ri, rk)] = min(ri, rk)
                k += 1

    labels = np.zeros((h, w), np.int32)
    root_label: dict[int, int] = {}
    for j in range(n):
        lab = root_label.setdefault(find(j), len(root_label) + 1)
        labels[rows[j], starts[j] : ends[j]] = lab
    return len(root_label) + 1, labels


def areas(labels: np.ndarray, n: int) -> np.ndarray:
    """Her etiketin piksel sayısı (0: arka plan)."""
    return np.bincount(labels.ravel(), minlength=n)
