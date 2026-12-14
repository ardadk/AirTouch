"""macOS fare arka ucu: pyautogui'nin Quartz katmanındaki üç sorunu giderir.

1. pyautogui her taşımadan sonra 10 ms uyur (DARWIN_CATCH_UP_TIME) ve iki kez konum sorgular:
   120 Hz imleç motorunu imkânsız kılar. Burada olay doğrudan gönderilir.
2. Tuş basılıyken pyautogui.moveTo `MouseMoved` gönderir; macOS bunu sürükleme saymaz
   (pencere/metin sürüklenmez). Burada basılıyken `LeftMouseDragged` gönderilir.
3. mouseDown/mouseUp tık sayacı (kCGMouseEventClickState) taşımaz: çift tık hiç oluşmaz.
   Burada sistemin çift tık süresi içinde ve yakın konumda gelen basışlar sayılır.
4. pyautogui.scroll(n) macOS'ta n SATIR kaydırır; Windows birimiyle (120 = bir çentik)
   verilen değer sayfayı uçurur. Burada çentik → piksel çevrilir: akıcı, trackpad benzeri.

pyobjc (Quartz, AppKit) pyautogui'nin macOS bağımlılığıdır; yeni paket gerekmez.
FAILSAFE korunur: her olaydan önce gerçek imleç köşede mi diye bakılır.
"""

from __future__ import annotations

import math
import time
from typing import Any

import Quartz
from AppKit import NSEvent

DOUBLE_CLICK_SLOP_PX = 6.0  # çift tıkta iki basış arası izin verilen kayma (ekran pt)
WHEEL_NOTCH = 120  # Windows tekerlek birimi: config'teki scroll_amount bu birimde
NOTCH_PX = 30  # bir çentiğin macOS'taki karşılığı (piksel)


class MacMouse:
    """pyautogui ile aynı adlar (moveTo, mouseDown, mouseUp, click); geri kalanı pyautogui'ye."""

    def __init__(self, pyautogui: Any) -> None:
        self._pg = pyautogui
        self.FailSafeException = pyautogui.FailSafeException
        self.left_down = False
        self.click_count = 0
        self._last_down_t = float("-inf")
        self._last_down_pos = (math.inf, math.inf)
        self._double_s = float(NSEvent.doubleClickInterval())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pg, name)  # size, position, scroll, rightClick, press, ...

    def _pos(self) -> tuple[float, float]:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (loc.x, loc.y)

    def _failsafe(self) -> None:
        if not self._pg.FAILSAFE:
            return
        x, y = self._pos()
        if (int(x), int(y)) in self._pg.FAILSAFE_POINTS:
            raise self.FailSafeException("FAILSAFE: fare ekran köşesinde")

    def _post(self, kind: int, x: float, y: float, clicks: int = 0) -> None:
        ev = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
        if clicks:
            Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventClickState, clicks)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def moveTo(self, x: float, y: float) -> None:
        self._failsafe()
        kind = Quartz.kCGEventLeftMouseDragged if self.left_down else Quartz.kCGEventMouseMoved
        self._post(kind, x, y)

    def mouseDown(self, x: float | None = None, y: float | None = None) -> None:
        self._failsafe()
        if x is None or y is None:
            x, y = self._pos()
        now = time.monotonic()
        near = math.dist((x, y), self._last_down_pos) <= DOUBLE_CLICK_SLOP_PX
        quick = now - self._last_down_t <= self._double_s
        self.click_count = self.click_count + 1 if near and quick else 1
        self._last_down_t, self._last_down_pos = now, (x, y)
        self._post(Quartz.kCGEventLeftMouseDown, x, y, self.click_count)
        self.left_down = True

    def mouseUp(self, x: float | None = None, y: float | None = None) -> None:
        self._failsafe()
        self.force_mouse_up(x, y)

    def force_mouse_up(self, x: float | None = None, y: float | None = None) -> None:
        """FAILSAFE denetimi olmadan bırakır (köşedeyken tuş basılı kalmasın)."""
        if x is None or y is None:
            x, y = self._pos()
        self._post(Quartz.kCGEventLeftMouseUp, x, y, max(self.click_count, 1))
        self.left_down = False

    def scroll(self, clicks: float) -> None:
        """`clicks` Windows biriminde (120 = bir çentik); macOS'a piksel olarak gönderilir."""
        self._failsafe()
        px = int(round(clicks / WHEEL_NOTCH * NOTCH_PX))
        if px:
            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, px)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def click(self, x: float | None = None, y: float | None = None) -> None:
        self.mouseDown(x, y)
        self.mouseUp(x, y)
