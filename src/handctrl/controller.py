"""Hareket olaylarını fare/klavye eylemlerine çevirir (pyautogui). Varsayılan: dry-run."""

from __future__ import annotations

import math
from typing import Any

from handctrl.config import ControllerConfig
from handctrl.types import EventType, Gesture, GestureEvent, Point

CLICK_ACTIONS = ("click_drag", "right_click")


def _default_backend() -> Any:
    import pyautogui

    pyautogui.FAILSAFE = True  # fareyi köşeye götürmek kontrolü durdurur; ASLA kapatılmaz
    pyautogui.PAUSE = 0  # her çağrı sonrası varsayılan 0.1 s bekleme FPS'i düşürür
    return pyautogui


class Controller:
    """Eylemler: move, press, click_drag, scroll, right_click, none, key:<tuş> (config `actions`).

    - press: harekete geçişte mouseDown, bitince mouseUp; kısa = tık, hareketli = sürükleme.
      İmleç `press_slop_px` aşılana dek yerinde tutulur.
    - click_drag: harekete geçişte sol tık; `drag_hold_ms` boyunca tutulursa mouseDown ile
      sürükleme, hareket bitince mouseUp.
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
        self.scroll_y: float | None = None
        self.scroll_acc = 0.0

    def toggle(self) -> bool:
        """Kontrolü açar/kapatır; açık ise True."""
        if not self.dry_run:
            self.release()
        self.dry_run = not self.dry_run
        print(f"Kontrol {'KAPALI (dry-run)' if self.dry_run else 'ACIK'}")
        return not self.dry_run

    def release(self) -> None:
        """Basılı kalan fare tuşunu bırakır."""
        if self.dragging:
            self._call("mouseUp")
            self.dragging = False

    def _call(self, name: str, *args: Any) -> None:
        if self.dry_run:
            if name != "moveTo":
                print(f"[dry-run] {name}{args if args else ''}")
            return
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
        platform = getattr(self.backend, "platformModule", None)
        if platform is not None:
            x, y = self.backend.position()
            platform._mouseUp(x, y, "left")

    def _click(self, name: str, now: float, at: Point | None) -> None:
        if (now - self.last_click) * 1000 >= self.cfg.click_cooldown_ms:
            self._call(name, *(at or ()))  # at verilirse tık o konumda (pyautogui.click(x, y))
            self.last_click = now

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
    ) -> None:
        """Bir karelik kontrol adımı: önce olaylar, sonra sürekli eylemler (taşıma, kaydırma).

        `click_at`: tıkın yapılacağı konum (el kapanmadan önceki imleç); yoksa fare olduğu yerde.
        """
        for ev in events:
            act = self.action_for(ev.gesture)
            if ev.type is EventType.START:
                if act == "click_drag":
                    self._click("click", now, click_at)
                    self.hold_start = now
                elif act == "press":
                    self.press_at = self.last_cursor
                    self._call("mouseDown")
                    self.dragging = not self.dry_run
                elif act == "right_click":
                    self._click("rightClick", now, click_at)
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
                if math.dist(cursor, self.press_at) < self.cfg.press_slop_px:
                    return
                self.press_at = None  # sürükleme başladı
            self._call("moveTo", *cursor)
            self.last_cursor = cursor
        if act == "scroll" and tip_y is not None:
            if self.scroll_y is not None:
                self.scroll_acc += self.scroll_y - tip_y  # parmak yukarı → yukarı kaydır
                while abs(self.scroll_acc) >= self.cfg.scroll_step_px:
                    sign = 1 if self.scroll_acc > 0 else -1
                    self._call("scroll", sign * self.cfg.scroll_amount)
                    self.scroll_acc -= sign * self.cfg.scroll_step_px
            self.scroll_y = tip_y
