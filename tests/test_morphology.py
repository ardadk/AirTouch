import cv2
import numpy as np

from handctrl.morphology import clean_mask, cut_wrist, fill_holes, largest_component
from handctrl.synthetic import hand_mask


def test_clean_mask_single_hole_free_region(cfg, noisy_hand_mask):
    for manual in (False, True):
        cfg.morphology.use_manual = manual
        clean, steps = clean_mask(noisy_hand_mask, cfg.morphology)
        n, _ = cv2.connectedComponents(clean)
        assert n == 2, "tek bileşen (arka plan + el)"
        assert np.array_equal(fill_holes(clean), clean), "delik kalmamalı"
        assert {"medyan", "acma", "kapama", "en_buyuk_bilesen", "bilek_kesimi"} <= set(steps)


def test_wrist_cut_removes_arm():
    m = hand_mask(0, radius=55, center=(400, 250))
    cut = cut_wrist(m, 1.3)
    assert cut[479, 400] == 0 and m[479, 400] == 255
    assert cut[250, 400] == 255  # avuç kalır


def test_small_component_means_no_hand():
    m = np.zeros((100, 100), np.uint8)
    m[10:20, 10:20] = 255
    assert not largest_component(m, min_area=500).any()
