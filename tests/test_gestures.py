"""Hareket sınıflandırma, durum makinesi, imleç izleme ve kontrolcü testleri."""

import numpy as np
import pytest

from handctrl.controller import Controller
from handctrl.gestures import GestureFilter, classify
from handctrl.tracking import CursorTracker
from handctrl.types import EventType, Gesture, HandFeatures

G = Gesture


def feats(n: int, solidity: float = 0.95) -> HandFeatures:
    return HandFeatures(n, (0, 0), (0, 0), 1000.0, solidity, 1.0, 0.0)


def test_classify_mapping(cfg):
    g = cfg.gestures
    assert classify(None, g) is G.NONE
    assert classify(feats(1), g) is G.POINT
    assert classify(feats(2), g) is G.TWO
    assert classify(feats(3), g) is G.THREE
    assert classify(feats(5), g) is G.PALM
    assert classify(feats(0, 0.95), g) is G.FIST
    assert classify(feats(0, 0.5), g) is G.NONE  # düşük solidity: yumruk değil


def run(seq, window=5, votes=4):
    f = GestureFilter(window, votes)
    out = []
    for i, g in enumerate(seq):
        out.append([(e.type, e.gesture) for e in f.update(g, float(i))])
    return f, out


def test_start_hold_end_sequence():
    f, out = run([G.POINT] * 5 + [G.FIST] * 5)
    assert out[3] == [(EventType.START, G.POINT)]  # 4. oyda aktifleşir
    assert out[4] == [(EventType.HOLD, G.POINT)]
    switch = out[3 + 5]  # FIST 4 oy aldığında
    assert switch == [(EventType.END, G.POINT), (EventType.START, G.FIST)]
    assert f.current is G.FIST


def test_flicker_is_suppressed():
    seq = [G.POINT] * 5 + [G.FIST, G.POINT, G.TWO, G.POINT, G.FIST, G.POINT] * 3
    f, out = run(seq)
    starts = [e for evs in out for e in evs if e[0] is EventType.START]
    assert starts == [(EventType.START, G.POINT)]
    assert f.current is G.POINT


def test_hand_lost_ends_gesture():
    f, out = run([G.PALM] * 5 + [G.NONE] * 5)
    assert (EventType.END, G.PALM) in [e for evs in out for e in evs]
    assert f.current is G.NONE


class FakeBackend:
    class FailSafeException(Exception):
        pass

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def size(self):
        return (1920, 1080)

    def __getattr__(self, name):
        def call(*args):
            if name == self.fail_on:
                raise FakeBackend.FailSafeException()
            self.calls.append((name, *args))

        return call


def make_ctrl(cfg, **kw):
    cfg.controller.dry_run = False
    b = FakeBackend(**kw)
    return Controller(cfg.controller, b), b


def drive(ctrl, seq, dt=0.05, cursor=(100, 100), tip_ys=None):
    f = GestureFilter(5, 4)
    for i, g in enumerate(seq):
        now = i * dt
        evs = f.update(g, now)
        ctrl.step(f.current, evs, cursor, tip_ys[i] if tip_ys else 200.0, now)


def names(b):
    return [c[0] for c in b.calls]


def test_point_moves_cursor(cfg):
    ctrl, b = make_ctrl(cfg)
    drive(ctrl, [G.POINT] * 8)
    assert names(b).count("moveTo") == 5  # aktifleştiği kareden itibaren


def test_fist_click_once_then_drag(cfg):
    ctrl, b = make_ctrl(cfg)
    drive(ctrl, [G.FIST] * 30 + [G.PALM] * 5)  # 30*50 ms = 1.5 s > drag_hold_ms
    n = names(b)
    assert n.count("click") == 1
    assert n.index("mouseDown") < n.index("mouseUp")
    assert "moveTo" in n[n.index("mouseDown") : n.index("mouseUp")]


def test_short_fist_is_click_only(cfg):
    ctrl, b = make_ctrl(cfg)
    drive(ctrl, [G.FIST] * 8 + [G.PALM] * 5)
    assert names(b) == ["click"]


def test_click_cooldown(cfg):
    ctrl, b = make_ctrl(cfg)
    seq = ([G.FIST] * 4 + [G.PALM] * 4) * 3  # ~400 ms aralıklarla üç geçiş
    drive(ctrl, seq, dt=0.02)
    assert names(b).count("click") == 1


def test_three_right_click(cfg):
    ctrl, b = make_ctrl(cfg)
    drive(ctrl, [G.THREE] * 10)
    assert names(b) == ["rightClick"]


def test_two_scrolls_with_finger_motion(cfg):
    ctrl, b = make_ctrl(cfg)
    ys = [200.0] * 5 + [200.0 - 4 * i for i in range(1, 11)]  # parmak 40 px yukarı
    drive(ctrl, [G.TWO] * 15, tip_ys=ys)
    scrolls = [c for c in b.calls if c[0] == "scroll"]
    assert len(scrolls) == 40 // cfg.controller.scroll_step_px
    assert all(c[1] > 0 for c in scrolls)


def test_dry_run_calls_nothing(cfg, capsys):
    cfg.controller.dry_run = True
    b = FakeBackend()
    ctrl = Controller(cfg.controller, b)
    drive(ctrl, [G.FIST] * 8 + [G.THREE] * 8)
    assert b.calls == []
    assert "[dry-run] click" in capsys.readouterr().out


def test_key_action(cfg):
    cfg.controller.actions["PALM"] = "key:space"
    ctrl, b = make_ctrl(cfg)
    drive(ctrl, [G.PALM] * 6)
    assert b.calls == [("press", "space")]


def test_failsafe_switches_to_dry_run(cfg):
    ctrl, b = make_ctrl(cfg, fail_on="click")
    drive(ctrl, [G.FIST] * 6)
    assert ctrl.dry_run is True


def test_toggle_releases_drag(cfg):
    ctrl, b = make_ctrl(cfg)
    drive(ctrl, [G.FIST] * 30)
    assert ctrl.dragging
    ctrl.toggle()
    assert ctrl.dry_run and not ctrl.dragging and names(b)[-1] == "mouseUp"


def tracker(cfg):
    return CursorTracker(cfg.tracking, (640, 480), (1920, 1080))


def test_tracker_maps_active_rect_linearly(cfg):
    t = tracker(cfg)
    x0, y0, x1, y1 = cfg.tracking.active_rect
    center = (int((x0 + x1) / 2 * 640), int((y0 + y1) / 2 * 480))
    x, y = t.update(center)
    assert x == pytest.approx(960, abs=4) and y == pytest.approx(540, abs=4)


def test_tracker_clamps_away_from_corners(cfg):
    x, y = tracker(cfg).update((0, 0))
    assert (x, y) == (cfg.tracking.screen_margin_px, cfg.tracking.screen_margin_px)


def test_tracker_suppresses_tremor(cfg):
    t = tracker(cfg)
    rng = np.random.default_rng(0)
    pts = [
        t.update((400 + rng.normal(0, 1.5), 150 + rng.normal(0, 1.5)), "tip", i / 30)
        for i in range(90)
    ]
    xs = np.array(pts[10:])
    # ±1.5 kamera px titreme ≈ ±10 ekran px; filtre + ölü bölge sonrası imleç neredeyse durur
    assert np.ptp(xs[:, 0]) <= 8 and np.ptp(xs[:, 1]) <= 8


def test_tracker_follows_fast_motion(cfg):
    t = tracker(cfg)
    for i in range(10):
        t.update((350, 150), "tip", i / 30)
    for i in range(10, 20):  # 300 kamera px/s ile 100 px sağa
        t.update((350 + 10 * (i - 9), 150), "tip", i / 30)
    for i in range(20, 26):  # durduktan sonra 6 kare (200 ms)
        p = t.update((450, 150), "tip", i / 30)
    target = t.map_to_screen((450, 150))[0]
    assert abs(p[0] - target) <= cfg.tracking.dead_zone_px * t.scale[0] + 1


def test_tracker_anchor_switch_does_not_jump(cfg):
    t = tracker(cfg)
    p = t.update((400, 150), "tip", 0.0)
    assert t.update((400, 250), "centroid", 0.033) == p  # çapa değişti, imleç sıçramaz


def test_tracker_rewind_returns_earlier_tip(cfg):
    t = tracker(cfg)
    for i in range(10):
        t.update((400, 150), "tip", i / 30)
    early = t.current()
    for i in range(10, 20):  # parmak kıvrılıyor: uç aşağı iniyor
        t.update((400, 150 + 4 * (i - 9)), "tip", i / 30)
    assert t.current() != early
    assert t.rewind(9 / 30) == early and t.current() == early


def test_click_at_given_position(cfg):
    ctrl, b = make_ctrl(cfg)
    f = GestureFilter(5, 4)
    for i in range(6):
        evs = f.update(G.FIST, i * 0.05)
        ctrl.step(f.current, evs, (500, 500), 200.0, i * 0.05, click_at=(123, 456))
    assert ("click", 123, 456) in b.calls
