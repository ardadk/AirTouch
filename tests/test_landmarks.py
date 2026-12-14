"""Landmark modu: eklem geometrisinden hareket, çimdik histerezisi ve bas/bırak eylemi."""

import math

import numpy as np
import pytest
from test_gestures import G, make_ctrl, names

from handctrl.__main__ import main
from handctrl.controller import platform_keys
from handctrl.landmarks import classify_landmarks, index_reach
from handctrl.types import EventType, GestureEvent


def hand(open_fingers: str, pinch: float | None = None) -> np.ndarray:
    """Sentetik 21 nokta; avuç boyu 1. `pinch`: başparmak-işaret ucu uzaklığı."""
    p = np.zeros((21, 3))
    for i, name in enumerate("imrp"):  # işaret, orta, yüzük, serçe
        k = 5 + 4 * i
        x = (i - 1) * 0.25
        p[k] = (x, -1, 0)
        p[k + 1] = (x, -1.45, 0)
        # açık: düz devam; kapalı: avuca geri kıvrık
        p[k + 3] = (x, -2.0, 0) if name in open_fingers else (x, -0.8, 0.2)
        p[k + 2] = (p[k + 1] + p[k + 3]) / 2
    p[4] = (-0.9, -0.8, 0)
    if pinch is not None:
        p[8] = (-0.55, -1.45, 0)  # yarı kıvrık işaret
        p[4] = p[8] + (-pinch, 0, 0)
    return p


@pytest.mark.parametrize(
    ("fingers", "expected"),
    [("", G.FIST), ("i", G.POINT), ("im", G.TWO), ("imr", G.THREE), ("imrp", G.PALM)]
    + [("ip", G.NONE), ("p", G.NONE)],
)
@pytest.mark.parametrize("deg", [0, 60, 180])
def test_gesture_is_rotation_invariant(cfg, fingers, expected, deg):
    a = math.radians(deg)
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    assert classify_landmarks(hand(fingers) @ rot.T, cfg.landmark) is expected


def test_pinch_hysteresis(cfg):
    c = cfg.landmark
    mid = (c.pinch_enter + c.pinch_exit) / 2
    assert classify_landmarks(hand("mrp", c.pinch_enter - 0.05), c) is G.PINCH
    assert classify_landmarks(hand("mrp", mid), c, pinched=False) is not G.PINCH
    assert classify_landmarks(hand("mrp", mid), c, pinched=True) is G.PINCH
    assert classify_landmarks(hand("mrp", c.pinch_exit + 0.05), c, pinched=True) is not G.PINCH


def test_fist_with_thumb_on_index_is_not_pinch(cfg):
    p = hand("")
    p[4] = p[8] + (0.05, 0, 0)
    assert classify_landmarks(p, cfg.landmark) is G.FIST


def press_ctrl(cfg, **kw):
    cfg.controller.actions = cfg.landmark.actions
    ctrl, b = make_ctrl(cfg, **kw)
    ctrl.step(G.POINT, [], (500, 500), None, 0.0)
    return ctrl, b


START = [GestureEvent(EventType.START, G.PINCH, 0.0)]
END = [GestureEvent(EventType.END, G.PINCH, 0.2)]


def test_short_pinch_is_still_click(cfg):
    ctrl, b = press_ctrl(cfg)
    ctrl.step(G.PINCH, START, (505, 500), None, 0.1)
    ctrl.step(G.PINCH, [], (508, 503), None, 0.2)  # slop içinde: imleç oynamaz
    ctrl.step(G.POINT, END, None, None, 0.3)
    assert names(b) == ["moveTo", "mouseDown", "mouseUp"]


def test_pinch_and_move_drags(cfg):
    ctrl, b = press_ctrl(cfg)
    ctrl.step(G.PINCH, START, (500, 500), None, 0.1)
    ctrl.step(G.PINCH, [], (600, 500), None, 0.2)
    ctrl.step(G.PINCH, [], (603, 500), None, 0.3)  # slop yalnızca başlangıçta
    ctrl.step(G.NONE, END, None, None, 0.4)  # el kaybolsa da tuş bırakılır
    assert names(b) == ["moveTo", "mouseDown", "moveTo", "moveTo", "mouseUp"]


def test_failsafe_during_drag_releases_button(cfg):
    ctrl, b = press_ctrl(cfg)
    released = []

    class Platform:
        @staticmethod
        def _mouseUp(x, y, button):
            released.append(button)

    b.platformModule = Platform
    b.position = lambda: (0, 0)
    ctrl.step(G.PINCH, START, (500, 500), None, 0.1)
    b.fail_on = "moveTo"
    ctrl.step(G.PINCH, [], (900, 500), None, 0.2)
    assert released == ["left"] and ctrl.dry_run and not ctrl.dragging


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], "landmark"), (["--tracker", "classic"], "classic"), (["--calibrate"], "classic")],
)
def test_cli_selects_tracker(monkeypatch, argv, expected):
    seen = []
    monkeypatch.setattr("handctrl.app.run", lambda cfg, **kw: seen.append(cfg.tracker) or 0)
    assert main(argv) == 0 and seen == [expected]


def test_pinch_survives_curling_index_while_held(cfg):
    c = cfg.landmark
    p = hand("mrp")
    p[8] = (-0.6, -0.85, 0)  # kıvrık işaret: uç-bilek / kök-bilek ≈ 1.0
    p[4] = p[8] + (-(c.pinch_enter - 0.05), 0, 0)
    assert c.pinch_hold_min_reach < index_reach(p) < c.pinch_min_reach
    assert classify_landmarks(p, c, pinched=False) is not G.PINCH  # başlarken kıvrık sayılmaz
    assert classify_landmarks(p, c, pinched=True) is G.PINCH  # basılıyken kopmaz


def test_fist_resets_pressed_button(cfg):
    cfg.landmark.actions["FIST"] = "reset"  # reset eylemi config'ten bir harekete atanabilir
    ctrl, b = press_ctrl(cfg)
    ctrl.step(G.PINCH, START, (500, 500), None, 0.1)
    assert ctrl.dragging
    fist = [END[0], GestureEvent(EventType.START, G.FIST, 0.0)]
    ctrl.step(G.FIST, fist, None, None, 0.3)
    hold = cfg.controller.reset_hold_ms / 1000
    ctrl.step(G.FIST, [GestureEvent(EventType.HOLD, G.FIST, hold)], None, None, 0.3 + hold)
    assert ctrl.just_reset
    assert not ctrl.dragging and ctrl.press_at is None and ctrl.scroll_y is None
    assert names(b).count("mouseUp") == 1  # bırakma bir kez


def test_brief_fist_does_not_reset(cfg):
    cfg.landmark.actions["FIST"] = "reset"
    cfg.controller.actions = cfg.landmark.actions
    ctrl, _ = make_ctrl(cfg)
    ctrl.step(G.FIST, [GestureEvent(EventType.START, G.FIST, 0.0)], None, None, 0.0)
    ctrl.step(G.FIST, [GestureEvent(EventType.HOLD, G.FIST, 0.1)], None, None, 0.1)
    assert not ctrl.just_reset


def test_bent_index_pointing_at_camera_is_point_not_fist(cfg):
    c = cfg.landmark
    p = hand("")
    p[8] = (-0.25, -1.5, -0.6)  # orta eklemde bükük, ama uç avucun dışında
    p[7] = (p[6] + p[8]) / 2
    assert index_reach(p) > c.fist_max_reach
    assert classify_landmarks(p, c) is G.POINT


def swipe_run(cfg, xs, dt=1 / 30):
    cfg.controller.actions = cfg.landmark.actions
    ctrl, b = make_ctrl(cfg)
    evs = [GestureEvent(EventType.START, G.PALM, 0.0)]
    for i, x in enumerate(xs):
        ctrl.step(G.PALM, evs if i == 0 else [], None, None, i * dt, hand_x=x)
    return [c for c in b.calls if c[0] == "hotkey"]


def test_palm_swipe_left_goes_to_right_space(cfg):
    xs = [400 - 20 * i for i in range(10)]  # ~300 ms'de 180 px sola
    assert swipe_run(cfg, xs) == [("hotkey", *platform_keys(cfg.controller.swipe_left_keys))]


def test_palm_swipe_right_once_despite_follow_through(cfg):
    xs = [200 + 25 * i for i in range(12)] + [500] * 5 + [500 - 25 * i for i in range(6)]
    assert swipe_run(cfg, xs) == [("hotkey", *platform_keys(cfg.controller.swipe_right_keys))]


def test_slow_palm_drift_does_not_swipe(cfg):
    xs = [300 + 2 * i for i in range(90)]  # 3 s'de 180 px: yavaş kayma
    assert swipe_run(cfg, xs) == []


def test_press_lands_at_rewound_position(cfg):
    ctrl, b = press_ctrl(cfg)
    ctrl.step(G.PINCH, START, (520, 510), None, 0.1, click_at=(500, 500))
    ctrl.step(G.PINCH, [], (525, 512), None, 0.2)  # basıştaki ele göre slop içinde
    ctrl.step(G.POINT, END, None, None, 0.3)
    assert names(b) == ["moveTo", "mouseDown", "mouseUp"]  # sürükleme değil, temiz tık
    assert ("mouseDown", 500, 500) in b.calls


def test_right_click_not_repeated_after_hand_flicker(cfg):
    cfg.controller.actions = cfg.landmark.actions
    ctrl, b = make_ctrl(cfg)
    three = [GestureEvent(EventType.START, G.PINCH_PINKY, 0.0)]
    ctrl.step(G.PINCH_PINKY, three, None, None, 0.0)
    ctrl.step(G.NONE, [GestureEvent(EventType.END, G.PINCH_PINKY, 0.5)], None, None, 0.5)
    ctrl.step(G.PINCH_PINKY, three, None, None, 1.0)  # el geri geldi: yine serçe çimdiği
    assert names(b).count("rightClick") == 1
    ctrl.step(G.POINT, [GestureEvent(EventType.START, G.POINT, 0.0)], None, None, 1.5)
    ctrl.step(G.PINCH_PINKY, three, None, None, 2.0)  # başka hareketten sonra yeni sağ tık
    assert names(b).count("rightClick") == 2


def test_swipe_survives_hand_dropout(cfg):
    # el savururken 4 kare kayboluyor (hand_x None), sonra uzakta yeniden görünüyor
    xs = [400, 390, 375, None, None, None, None, 280, 260]
    assert swipe_run(cfg, xs) == [("hotkey", *platform_keys(cfg.controller.swipe_left_keys))]


def test_three_and_two_no_longer_act(cfg):
    cfg.controller.actions = cfg.landmark.actions
    ctrl, b = make_ctrl(cfg)
    for i, g in enumerate((G.TWO, G.THREE)):
        ctrl.step(g, [GestureEvent(EventType.START, g, 0.0)], None, 200.0 - 50 * i, i * 0.1)
        ctrl.step(g, [], None, 100.0 - 50 * i, i * 0.1 + 0.05)
    assert b.calls == []  # ne kaydırma ne sağ tık


def test_fist_scrolls_with_wrist(cfg):
    cfg.controller.actions = cfg.landmark.actions
    ctrl, b = make_ctrl(cfg)
    ctrl.step(G.FIST, [GestureEvent(EventType.START, G.FIST, 0.0)], None, 300.0, 0.0)
    ctrl.step(G.FIST, [], None, 300.0 - 3 * cfg.controller.scroll_step_px, 0.1)  # avuç yukarı
    assert names(b) == ["scroll"] * 3
    # scroll_invert: el yukarı → sayfa aşağı (negatif); kapalıyken yukarı (pozitif)
    up = all(c[1] > 0 for c in b.calls)
    assert up is not cfg.controller.scroll_invert


def pinky_pinch(gap: float) -> np.ndarray:
    """Başparmak serçe ucuna `gap` uzaklıkta (işaret tarafından); işaret/orta/yüzük açık.

    Ölçülen kullanıcı pozunun karşılığı (başparmak-serçe oranı 0.14, serçe uzanımı 1.19).
    """
    p = hand("imr")
    p[20] = (0.3, -1.35, 0)  # başparmağa doğru kıvrık serçe (uzanım ~1.24)
    p[19] = (p[18] + p[20]) / 2
    p[4] = p[20] + (-gap, 0, 0)
    return p


def test_thumb_pinky_pinch_is_right_click_gesture(cfg):
    c = cfg.landmark
    assert classify_landmarks(pinky_pinch(0.14), c) is G.PINCH_PINKY  # ölçülen değer
    assert classify_landmarks(pinky_pinch(c.pinch_enter + 0.3), c) is not G.PINCH_PINKY


def test_pinky_pinch_hysteresis_and_no_stealing(cfg):
    c = cfg.landmark
    mid = (c.pinch_enter + c.pinch_exit) / 2
    assert classify_landmarks(pinky_pinch(mid), c, pinky_pinched=True) is G.PINCH_PINKY
    assert classify_landmarks(pinky_pinch(mid), c) is not G.PINCH_PINKY
    # işaret çimdiği basılıyken başparmak serçeye kaysa da sol tuş bırakılmadan sağ tık olmaz
    p = hand("mrp", c.pinch_enter - 0.05)
    p[20] = p[4] + (0.02, 0, 0)
    assert classify_landmarks(p, c, pinched=True) is G.PINCH


def test_thumb_between_index_and_pinky_is_not_right_click(cfg):
    c = cfg.landmark
    p = pinky_pinch(0.2)
    p[8] = p[4] + (0.3, 0, 0)  # işaret de yakın: oran farkı marjın altında
    assert classify_landmarks(p, c) is not G.PINCH_PINKY


def test_fist_is_not_pinky_pinch(cfg):
    p = hand("")
    p[4] = p[20] + (-0.1, 0, 0)  # yumrukta başparmak katlanmış serçeye yakın
    assert classify_landmarks(p, cfg.landmark) is G.FIST


def test_swipe_return_stroke_is_swallowed(cfg):
    out = [400 - 25 * i for i in range(8)]  # sola savur
    back = [225] * 22 + [225 + 25 * i for i in range(8)]  # ~730 ms sonra eli geri getir
    assert swipe_run(cfg, out + back) == [
        ("hotkey", *platform_keys(cfg.controller.swipe_left_keys))
    ]


@pytest.mark.parametrize(
    ("platform", "left"),
    [
        ("darwin", ["ctrl", "right"]),
        ("win32", ["ctrl", "win", "right"]),
        ("linux", ["ctrl", "alt", "right"]),
    ],
)
def test_swipe_keys_follow_platform(cfg, platform, left):
    assert platform_keys(cfg.controller.swipe_left_keys, platform) == left
    assert platform_keys(cfg.controller.swipe_left_keys, "freebsd") == []
