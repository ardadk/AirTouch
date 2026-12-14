import numpy as np
import pytest

from handctrl.app import Pipeline
from handctrl.contour import find_hand_contour
from handctrl.features import angle_deg, extract_features
from handctrl.morphology import clean_mask
from handctrl.synthetic import hand_frame, hand_mask


def count(mask, cfg):
    clean, _ = clean_mask(mask, cfg.morphology)
    hc = find_hand_contour(clean, cfg.contour)
    return extract_features(hc, cfg.features)


def test_law_of_cosines():
    far = np.array([0.0, 0.0])
    assert angle_deg(far, np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(90)
    assert angle_deg(far, np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(180)


@pytest.mark.parametrize("fingers", range(6))
@pytest.mark.parametrize("radius", [45, 55, 65])
@pytest.mark.parametrize("tilt", [-12, 0, 12])
def test_synthetic_finger_count(cfg, fingers, radius, tilt):
    f = count(hand_mask(fingers, radius=radius, tilt_deg=tilt), cfg)
    assert f.finger_count == fingers


def test_fingertip_is_topmost_for_point(cfg):
    m = hand_mask(1, center=(450, 260), radius=55)
    f = count(m, cfg)
    assert abs(f.fingertip[0] - 450) <= 3
    assert f.fingertip[1] < 260 - 55 * 1.8  # parmak ucu, avucun epey üstünde


def test_fist_has_high_solidity(cfg):
    assert count(hand_mask(0), cfg).solidity > cfg.gestures.fist_min_solidity


@pytest.mark.parametrize("fingers", range(6))
def test_full_pipeline_on_noisy_frames(cfg, fingers):
    rng = np.random.default_rng(fingers)
    pipe = Pipeline(cfg)
    result = pipe.process(hand_frame(fingers, rng))
    assert result.features is not None
    assert result.features.finger_count == fingers
    assert "sonuc" in result.steps


def test_no_hand_on_empty_frame(cfg, rng):
    result = Pipeline(cfg).process(hand_frame(None, rng))
    assert result.features is None
