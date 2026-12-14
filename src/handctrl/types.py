"""Boru hattı boyunca taşınan veri tipleri.

Koordinat düzeni her yerde (x, y); NumPy indekslemesinde [y, x].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

Point = tuple[int, int]
Box = tuple[int, int, int, int]  # (x0, y0, x1, y1), x1/y1 hariç
Rect = tuple[int, int, int, int]  # (x, y, w, h): OpenCV boundingRect düzeni


class Gesture(str, Enum):
    NONE = "NONE"
    POINT = "POINT"
    FIST = "FIST"
    TWO = "TWO"
    THREE = "THREE"
    PALM = "PALM"
    PINCH = "PINCH"  # başparmak + işaret ucu birleşik; yalnızca landmark modunda
    PINCH_PINKY = "PINCH_PINKY"  # başparmak + serçe ucu (sağ tık); yalnızca landmark modunda


class EventType(str, Enum):
    START = "GESTURE_START"
    HOLD = "GESTURE_HOLD"
    END = "GESTURE_END"


@dataclass(frozen=True)
class GestureEvent:
    type: EventType
    gesture: Gesture
    duration: float  # hareketin başlangıcından beri geçen süre (s)


@dataclass
class HandContour:
    contour: np.ndarray  # (N, 1, 2) int32, approxPolyDP sonrası
    hull: np.ndarray  # (M, 1, 2) örtü noktaları
    defects: np.ndarray  # (K, 4): başlangıç, bitiş, en uzak nokta indeksleri, derinlik*256
    centroid: tuple[float, float]
    area: float
    hull_area: float
    bbox: Rect
    moments: dict[str, float]


@dataclass
class Defect:
    start: Point
    end: Point
    far: Point
    depth: float  # px
    angle: float  # derece
    valid: bool  # parmak arası sayıldı mı


@dataclass
class HandFeatures:
    finger_count: int
    fingertip: Point
    centroid: Point
    area: float
    solidity: float  # alan / örtü alanı
    far_ratio: float  # en uzak örtü noktası uzaklığı / eşdeğer yarıçap
    orientation_deg: float  # ana eksen açısı (ikinci dereceden momentler)
    defects: list[Defect] = field(default_factory=list)


@dataclass
class FrameResult:
    frame: np.ndarray  # önişlenmiş BGR kare
    mask: np.ndarray  # son el maskesi
    roi: Box
    contour: HandContour | None
    features: HandFeatures | None
    steps: dict[str, np.ndarray] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    face_boxes: list[Box] = field(default_factory=list)
    # Yalnızca landmark modunda dolu (klasik hatta None):
    gesture: Gesture | None = None  # hazır ham etiket
    landmarks: np.ndarray | None = None  # (21, 2) eklem noktaları, px
    pointer: tuple[float, float] | None = None  # imleci süren nokta
    pinch: float | None = None  # çimdik oranı
