"""Sentetik el maskesi ve kare üreten fixture'lar.

`python tests/conftest.py` tests/data altına örnek PNG kareleri yazar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from handctrl.config import Config, load_config
from handctrl.synthetic import hand_frame, hand_mask

DATA = Path(__file__).parent / "data"


@pytest.fixture
def cfg() -> Config:
    return load_config()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def noisy_hand_mask(rng: np.random.Generator) -> np.ndarray:
    """Tuz-biber gürültülü, içinde delikler olan 5 parmaklı el maskesi."""
    m = hand_mask(5)
    noise = rng.random(m.shape)
    m[noise < 0.01] = 255  # dışarıda yanlış pozitifler
    inside = (m > 0) & (noise > 0.99)
    m[inside] = 0  # içeride delikler
    m[250:256, 450:456] = 0  # kapamanın kapatamayacağı kadar büyük bir delik
    return m


@pytest.fixture
def hand_frames(rng: np.random.Generator) -> dict[int, np.ndarray]:
    """0-5 parmaklı renkli sentetik kareler."""
    return {n: hand_frame(n, rng) for n in range(6)}


if __name__ == "__main__":
    import cv2

    DATA.mkdir(exist_ok=True)
    r = np.random.default_rng(42)
    for n in (0, 1, 2, 3, 5):
        cv2.imwrite(str(DATA / f"hand_{n}.png"), hand_frame(n, r))
    print("tests/data güncellendi")
