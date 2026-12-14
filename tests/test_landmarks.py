"""Landmark modu: eklem geometrisinden hareket, çimdik histerezisi ve bas/bırak eylemi."""

import math

import numpy as np
import pytest
from test_gestures import G, make_ctrl, names

from handctrl.__main__ import main
from handctrl.landmarks import classify_landmarks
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
