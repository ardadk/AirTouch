import numpy as np

from handctrl.calibration import compute_skin_hist, normalize_hist, sample_boxes
from handctrl.preprocess import roi_box
from handctrl.segmentation import segment, skin_mask_hsv, skin_mask_ycrcb
from handctrl.synthetic import hand_frame, hand_mask


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return (a & b).sum() / (a | b).sum()


def test_ycrcb_mask_finds_hand(cfg, hand_frames):
    s = cfg.segmentation
    mask = skin_mask_ycrcb(hand_frames[5], s.ycrcb_lower, s.ycrcb_upper)
    assert _iou(mask, hand_mask(5)) > 0.95


def test_manual_ycrcb_mask_close_to_opencv(cfg, hand_frames):
    s = cfg.segmentation
    a = skin_mask_ycrcb(hand_frames[3], s.ycrcb_lower, s.ycrcb_upper)
    b = skin_mask_ycrcb(hand_frames[3], s.ycrcb_lower, s.ycrcb_upper, manual=True)
    assert (a != b).mean() < 0.001  # yalnızca eşik sınırındaki ±1 yuvarlama farkları


def test_hsv_mask_finds_hand(cfg, hand_frames):
    s = cfg.segmentation
    assert _iou(skin_mask_hsv(hand_frames[2], s.hsv_lower, s.hsv_upper), hand_mask(2)) > 0.9


def test_backprojection_after_calibration(cfg, rng):
    boxes = sample_boxes(roi_box((480, 640), cfg.preprocess.roi), cfg.calibration)
    xs = [x + w / 2 for x, _, w, _ in boxes]
    ys = [y + h / 2 for _, y, _, h in boxes]
    center = (int(np.mean(xs)), int(np.mean(ys)))  # kullanıcı avucunu kutuların üstüne koyar
    img = hand_frame(5, rng, center=center, radius=60)
    hist = normalize_hist(compute_skin_hist(img, boxes, cfg.calibration.bins))
    cfg.segmentation.method = "backproject"
    mask, debug = segment(img, cfg.segmentation, hist)
    assert "olasilik_haritasi" in debug
    assert _iou(mask, hand_mask(5, center=center, radius=60)) > 0.9


def test_mog2_detects_entering_hand(cfg, rng):
    from handctrl.background import BackgroundSubtractor

    bg = BackgroundSubtractor(cfg.background)
    for _ in range(cfg.background.warmup_frames):
        bg.apply(hand_frame(None, rng, specks=0))
    assert bg.ready
    fg = bg.apply(hand_frame(3, rng, specks=0))
    hand = hand_mask(3) > 0
    assert (fg[hand] > 0).mean() > 0.95  # el ön plan
    assert (fg[~hand] > 0).mean() < 0.1  # arka plan değil (genişletme payı hariç)


def test_face_masker_loads(cfg, rng):
    from handctrl.background import FaceMasker

    fm = FaceMasker(cfg.background)
    mask = hand_mask(2)
    out, boxes = fm.apply(hand_frame(2, rng), mask)
    assert boxes == [] and (out == mask).all()  # sentetik karede yüz yok
