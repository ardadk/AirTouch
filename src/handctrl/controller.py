"""Hareket olaylarını fare/klavye eylemlerine çevirir (pyautogui). Varsayılan: dry-run."""

from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from handctrl.config import ControllerConfig
from handctrl.types import EventType, Gesture, GestureEvent, Point

CLICK_ACTIONS = ("click_drag", "right_click")


def platform_keys(keys: dict[str, list[str]], platform: str = sys.platform) -> list[str]:
    """İşletim sistemine göre kısayol (darwin, win32, linux); tanımsızsa boş (eylem yok)."""
    for name, value in keys.items():
        if platform.startswith(name):
            return list(value)
    return []


def _default_backend() -> Any:
    import pyautogui

    pyautogui.FAILSAFE = True  # fareyi köşeye götürmek kontrolü durdurur; ASLA kapatılmaz
    pyautogui.PAUSE = 0  # her çağrı sonrası varsayılan 0.1 s bekleme FPS'i düşürür
    if sys.platform == "darwin":
        from handctrl.macmouse import MacMouse

        return MacMouse(pyautogui)  # sürükleme olayı, çift tık sayacı, 10 ms beklemesiz taşıma
    return pyautogui


class CursorMotor:
    """İmleci kamera hızından (~30 Hz) bağımsız, sabit yüksek hızda hedefe süren iş parçacığı.

    Kamera her karede yeni bir hedef verir; motor `hz` frekansında imleci hedefe doğru
    `gain` oranında yaklaştırır (birinci dereceden alçak geçiren süzgeç, zaman sabiti
    ≈ 1/(hz·gain)). Böylece 30 Hz'lik basamaklar ekranda 120 Hz'lik akıcı harekete dönüşür.
    """

    def __init__(self, move: Callable[[int, int], None], hz: float, gain: float) -> None:
        self.move, self.period, self.gain = move, 1.0 / hz, gain
        self.target: tuple[float, float] | None = None
        self.pos: tuple[float, float] | None = None
        self.sent: tuple[int, int] | None = None
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="cursor-motor", daemon=True)
        self.thread.start()

    def set_target(self, p: tuple[float, float]) -> None:
        with self.lock:
            self.target = (float(p[0]), float(p[1]))
            if self.pos is None:
                self.pos = self.target

    def snap(self) -> None:
        """İmleci hemen hedefe koyar (tık/basış tam nişan alınan yerde olsun)."""
        with self.lock:
            if self.target is None:
                return
            self.pos = self.target
        self._emit()

    def _emit(self) -> None:
        with self.lock:
            if self.pos is None:
                return
            p = (int(round(self.pos[0])), int(round(self.pos[1])))
            if p == self.sent:
                return
            self.sent = p
        self.move(*p)

    def _run(self) -> None:
        nxt = time.perf_counter()
        while not self._stop.is_set():
            with self.lock:
                if self.target is not None and self.pos is not None:
                    px, py = self.pos
                    tx, ty = self.target
                    self.pos = (px + (tx - px) * self.gain, py + (ty - py) * self.gain)
            self._emit()
            nxt += self.period
            delay = nxt - time.perf_counter()
            if delay > 0:
                self._stop.wait(delay)
            else:
                nxt = time.perf_counter()

    def stop(self) -> None:
        self._stop.set()
        self.thread.join(timeout=1.0)


class Controller:
    """Eylemler: move, press, click_drag, scroll, right_click, swipe, reset, none, key:<tuş>.

    - press: harekete geçişte mouseDown, bitince mouseUp; kısa = tık, hareketli = sürükleme.
      İmleç `press_slop_px` aşılana dek yerinde tutulur.
    - click_drag: harekete geçişte sol tık; `drag_hold_ms` boyunca tutulursa mouseDown ile
      sürükleme, hareket bitince mouseUp.
    - swipe: el `swipe_window_ms` içinde `swipe_px` yatay giderse kısayol (masaüstü geçişi).
    - Tıklamalar yalnızca GESTURE_START'ta ve `click_cooldown_ms` bekleme süresiyle.
    - dry_run: eylemler yalnızca konsola yazılır (imleç hareketi hariç: her karede olur).
    - FAILSAFE tetiklenirse kontrol otomatik olarak dry-run'a döner.
    """

    def __init__(self, cfg: ControllerConfig, backend: Any = None) -> None:
        self.cfg = cfg
        self.backend = backend if backend is not None else _default_backend()
        self.dry_run = cfg.dry_run
        self.screen_size: tuple[int, int] = tuple(self.backend.size())
        self.last_click = float("-inf")
        self.hold_start: float | None = None
        self.dragging = False
        self.last_cursor: Point | None = None
        self.press_at: Point | None = None  # slop aşılana dek basılan konum
        self.press_ref: Point | None = None  # slop bu konuma göre ölçülür (basıştaki el)
        self.scroll_y: float | None = None
        self.scroll_acc = 0.0
        self.motor: CursorMotor | None = None
        self.swipe_track: deque[tuple[float, float]] = deque()
        self.reset_armed = False
        self.right_armed = True  # sağ tık bir kez; el başka harekete geçince yeniden kurulur
        self.just_reset = False  # bu adımda sıfırlandı mı (uygulama imleç izleyiciyi de sıfırlar)
        self.last_swipe = float("-inf")
        self.last_swipe_dir = 0
        self.lock = threading.RLock()  # motor iş parçacığı da _call kullanır

    def start_motor(self, hz: float, gain: float) -> None:
        """İmleç taşımayı ayrı iş parçacığına alır (hz <= 0 ise her karede doğrudan taşınır)."""
        if hz > 0 and self.motor is None:
            self.motor = CursorMotor(lambda x, y: self._call("moveTo", x, y), hz, gain)

    def stop_motor(self) -> None:
        if self.motor is not None:
            self.motor.stop()
            self.motor = None

    def _snap(self) -> None:
        if self.motor is not None:
            self.motor.snap()

    def toggle(self) -> bool:
        """Kontrolü açar/kapatır; açık ise True."""
        if not self.dry_run:
            self.release()
        self.dry_run = not self.dry_run
        print(f"Kontrol {'KAPALI (dry-run)' if self.dry_run else 'ACIK'}")
        return not self.dry_run

    def reset(self) -> None:
        """Durumu başa döndürür: basılı tuş bırakılır, tık/sürükleme/kaydırma durumu silinir."""
        self.release()
        self.hold_start = self.press_at = self.press_ref = self.scroll_y = None
        self.scroll_acc = 0.0
        self.swipe_track.clear()
        print("Sifirlandi: tus birakildi, durum basa dondu.")

    def release(self) -> None:
        """Basılı kalan fare tuşunu bırakır."""
        if self.dragging:
            self._call("mouseUp")
            self.dragging = False

    def _call(self, name: str, *args: Any) -> None:
        with self.lock:
            if self.dry_run:
                if name != "moveTo":
                    print(f"[dry-run] {name}{args if args else ''}")
                return
            if name != "moveTo":  # canlı ayar için: gerçek eylemler de konsola yazılır
                print(f"[eylem] {name}{args if args else ''}", flush=True)
            failsafe = getattr(self.backend, "FailSafeException", ())
            try:
                getattr(self.backend, name)(*args)
            except failsafe:
                print("FAILSAFE: fare köşede, kontrol kapatıldı.")
                self.dry_run = True
                if self.dragging:
                    self._force_mouse_up()
                self.dragging = False

    def _force_mouse_up(self) -> None:
        """FAILSAFE sırasında sol tuş basılı kalmasın.

        Fare köşedeyken pyautogui.mouseUp da istisna atar; FAILSAFE'i kapatmadan tuşu
        bırakmak için platform katmanı doğrudan çağrılır.
        """
        force = getattr(type(self.backend), "force_mouse_up", None)
        if force is not None:  # macmouse.MacMouse
            self.backend.force_mouse_up()
            return
        platform = getattr(self.backend, "platformModule", None)
        if platform is not None:
            x, y = self.backend.position()
            platform._mouseUp(x, y, "left")

    def _click(self, name: str, now: float, at: Point | None) -> None:
        if (now - self.last_click) * 1000 >= self.cfg.click_cooldown_ms:
            if at is None:
                self._snap()
            self._call(name, *(at or ()))  # at verilirse tık o konumda (pyautogui.click(x, y))
            self.last_click = now

    def _swipe(self, x: float, now: float) -> None:
        """Hızlı yatay savurmayı bulur: pencere içindeki en eski konumdan uzaklık eşiği aşarsa.

        İz, el birkaç kare kaybolsa (hızlı savurmada bulanıklık) da pencere süresince korunur:
        el uzakta yeniden görünürse geçiş yine tetiklenir.
        """
        track = self.swipe_track
        track.append((now, x))
        while track and (now - track[0][0]) * 1000 > self.cfg.swipe_window_ms:
            track.popleft()
        if (now - self.last_swipe) * 1000 < self.cfg.swipe_cooldown_ms:
            return
        dx = x - track[0][1]
        if abs(dx) >= self.cfg.swipe_px:
            d = 1 if dx > 0 else -1
            since = (now - self.last_swipe) * 1000
            if d == -self.last_swipe_dir and since < self.cfg.swipe_reverse_block_ms:
                track.clear()  # eli geri getirme hareketi: yut
                return
            keys = platform_keys(self.cfg.swipe_right_keys if d > 0 else self.cfg.swipe_left_keys)
            if keys:
                self._call("hotkey", *keys)
            self.last_swipe, self.last_swipe_dir = now, d
            track.clear()

    def action_for(self, g: Gesture) -> str:
        return self.cfg.actions.get(g.value, "none")

    def step(
        self,
        current: Gesture,
        events: list[GestureEvent],
        cursor: Point | None,
        tip_y: float | None,
        now: float,
        click_at: Point | None = None,
        hand_x: float | None = None,
    ) -> None:
        """Bir karelik kontrol adımı: önce olaylar, sonra sürekli eylemler (taşıma, kaydırma).

        `click_at`: tıkın yapılacağı konum (el kapanmadan önceki imleç); yoksa fare olduğu yerde.
        `hand_x`: avuç merkezinin kamera x'i; yalnızca el swipe pozundayken (ham veya kararlı)
        verilir, geri kalan karelerde None.
        """
        self.just_reset = False
        for ev in events:
            act = self.action_for(ev.gesture)
            if act == "reset":
                if ev.type is EventType.START:
                    self.reset_armed = True
                elif (
                    ev.type is EventType.HOLD
                    and self.reset_armed
                    and ev.duration * 1000 >= self.cfg.reset_hold_ms
                ):
                    self.reset_armed = False
                    self.reset()
                    self.just_reset = True
                continue
            if ev.type is EventType.START:
                if act == "click_drag":
                    self._click("click", now, click_at)
                    self.hold_start = now
                elif act == "press":
                    # slop, basış anındaki el konumuna göre: geri sarma farkı sürükleme sayılmaz
                    self.press_ref = cursor if cursor is not None else self.last_cursor
                    if click_at is not None:  # el kapanmadan önceki konumda bas
                        self.press_at = click_at
                        if self.motor is not None:
                            self.motor.set_target(click_at)
                        self._snap()
                        self._call("mouseDown", *click_at)
                    else:
                        self.press_at = self.last_cursor
                        self._snap()
                        self._call("mouseDown")
                    self.dragging = not self.dry_run
                elif act == "right_click":
                    # el bir an kaybolup (NONE) THREE'ye dönerse ikinci sağ tık olmasın
                    if self.right_armed:
                        self._click("rightClick", now, click_at)
                        self.right_armed = False
                elif act == "scroll":
                    self.scroll_y, self.scroll_acc = tip_y, 0.0
                elif act.startswith("key:"):
                    self._call("press", act[4:])
            elif ev.type is EventType.END:
                if act == "click_drag":
                    self.hold_start = None
                    self.release()
                elif act == "press":
                    if self.dry_run:
                        self._call("mouseUp")
                    self.release()
                elif act == "scroll":
                    self.scroll_y = None

        act = self.action_for(current)
        # Sağ tık yeniden kurulur: el başka bir harekete geçince.
        if current is not Gesture.NONE and act != "right_click":
            self.right_armed = True
        if hand_x is not None:
            self._swipe(hand_x, now)
        if (
            act == "click_drag"
            and self.hold_start is not None
            and not self.dragging
            and (now - self.hold_start) * 1000 >= self.cfg.drag_hold_ms
        ):
            self._call("mouseDown")
            self.dragging = True
        if cursor is not None and (act == "move" or self.dragging):
            if act == "press" and self.press_at is not None:
                ref = self.press_ref or self.press_at
                if math.dist(cursor, ref) < self.cfg.press_slop_px:
                    return
                self.press_at = None  # sürükleme başladı
            if self.motor is not None:
                self.motor.set_target(cursor)
            else:
                self._call("moveTo", *cursor)
            self.last_cursor = cursor
        if act == "scroll" and tip_y is not None:
            if self.scroll_y is not None:
                # el yukarı → yukarı kaydır; scroll_invert ile ters (el aşağı → yukarı)
                sign = -1 if self.cfg.scroll_invert else 1
                self.scroll_acc += sign * (self.scroll_y - tip_y)
                while abs(self.scroll_acc) >= self.cfg.scroll_step_px:
                    sign = 1 if self.scroll_acc > 0 else -1
                    self._call("scroll", sign * self.cfg.scroll_amount)
                    self.scroll_acc -= sign * self.cfg.scroll_step_px
            self.scroll_y = tip_y
