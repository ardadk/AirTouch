"""Çizimler, debug mozaiği ve ara adımları PNG olarak kaydetme."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from handctrl.types import FrameResult, Gesture

GREEN, BLUE, RED, YELLOW = (0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255)
WHITE, GRAY, MAGENTA, DARK_RED = (255, 255, 255), (128, 128, 128), (255, 0, 255), (0, 0, 120)
# 21 eklem noktasını birleştiren iskelet
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10)]
HAND_BONES += [(10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17)]
HAND_BONES += [(17, 18), (18, 19), (19, 20)]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def put_lines(img: np.ndarray, lines: list[str], origin: tuple[int, int] = (8, 22)) -> None:
    """Okunaklı metin: siyah kontur + beyaz yazı (putText yalnızca ASCII çizer)."""
    x, y = origin
    for line in lines:
        cv2.putText(img, line, (x, y), FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
        y += 22


def draw_overlay(result: FrameResult, lines: list[str] | None = None) -> np.ndarray:
    """Kontur (yeşil), örtü (mavi), kusurlar (kırmızı), parmak ucu (sarı), ROI (gri), yüz (mor)."""
    img = result.frame.copy()
    x0, y0, x1, y1 = result.roi
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), GRAY, 1)
    for fx0, fy0, fx1, fy1 in result.face_boxes:
        cv2.rectangle(img, (fx0, fy0), (fx1, fy1), MAGENTA, 2)
    hc, f = result.contour, result.features
    if hc is not None:
        cv2.drawContours(img, [hc.contour], -1, GREEN, 2)
        cv2.polylines(img, [hc.hull], True, BLUE, 2)
    if f is not None:
        for d in f.defects:
            if d.valid:
                cv2.line(img, d.start, d.far, RED, 1)
                cv2.line(img, d.end, d.far, RED, 1)
                cv2.circle(img, d.far, 6, RED, -1)
            else:
                cv2.circle(img, d.far, 3, DARK_RED, -1)
        if result.landmarks is None:
            cv2.circle(img, f.centroid, 5, WHITE, -1)
            cv2.circle(img, f.fingertip, 9, YELLOW, -1)
    if result.landmarks is not None:
        pts = result.landmarks.astype(int)
        for a, b in HAND_BONES:
            cv2.line(img, tuple(map(int, pts[a])), tuple(map(int, pts[b])), GREEN, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, (int(p[0]), int(p[1])), 3, WHITE, -1)
        if result.pointer is not None:  # imleci süren nokta; çimdikte kırmızı
            pinch = result.gesture in (Gesture.PINCH, Gesture.PINCH_PINKY)
            color = RED if pinch else YELLOW
            cv2.circle(img, (int(result.pointer[0]), int(result.pointer[1])), 9, color, -1)
    if lines:
        put_lines(img, lines)
    return img


def mosaic(images: dict[str, np.ndarray], tile_width: int, cols: int) -> np.ndarray:
    """Ara adımları etiketli ızgara hâlinde tek görüntüde birleştirir."""
    tiles = []
    for name, im in images.items():
        im = to_bgr(im)
        h = int(im.shape[0] * tile_width / im.shape[1])
        t = cv2.resize(im, (tile_width, h), interpolation=cv2.INTER_AREA)
        put_lines(t, [name], (6, 18))
        tiles.append(t)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def imwrite(path: Path, img: np.ndarray) -> None:
    """Unicode yol destekli imwrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise OSError(f"Kodlanamadı: {path}")
    path.write_bytes(buf.tobytes())


def save_steps(steps: dict[str, np.ndarray], out_dir: Path, prefix: str) -> list[Path]:
    """Her adımı `<prefix>_<sıra>_<ad>.png` olarak kaydeder (rapor görselleri)."""
    paths = []
    for i, (name, im) in enumerate(steps.items()):
        p = out_dir / f"{prefix}_{i:02d}_{name}.png"
        imwrite(p, im)
        paths.append(p)
    return paths
