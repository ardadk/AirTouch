"""Kural tabanlı hareket sınıflandırma + zamansal filtre (çoğunluk oylaması, durum makinesi)."""

from __future__ import annotations

from collections import Counter, deque

from handctrl.config import GesturesConfig
from handctrl.types import EventType, Gesture, GestureEvent, HandFeatures


def classify(features: HandFeatures | None, cfg: GesturesConfig) -> Gesture:
    """Tek karelik ham etiket: parmak sayısı → hareket (config eşlemesi).

    0 parmak yalnızca solidity yüksekse FIST sayılır; aksi hâlde şekil belirsizdir (NONE).
    """
    if features is None:
        return Gesture.NONE
    g = Gesture(cfg.finger_map.get(features.finger_count, "NONE"))
    if g is Gesture.FIST and features.solidity < cfg.fist_min_solidity:
        return Gesture.NONE
    return g


class GestureFilter:
    """Son `window` karede çoğunluk oylaması; en az `min_votes` oy alan etiket aktif olur.

    Durum makinesi: aktif hareket değişince önce eskisi için GESTURE_END, sonra yenisi için
    GESTURE_START; değişmezse her karede GESTURE_HOLD (NONE için olay üretilmez).
    Yeterli çoğunluk yoksa mevcut durum korunur: hızlı geçişlerde titreme olmaz.
    """

    def __init__(self, window: int, min_votes: int) -> None:
        self.history: deque[Gesture] = deque(maxlen=window)
        self.min_votes = min_votes
        self.current = Gesture.NONE
        self.since = 0.0

    def update(self, raw: Gesture, now: float) -> list[GestureEvent]:
        self.history.append(raw)
        top, votes = Counter(self.history).most_common(1)[0]
        events: list[GestureEvent] = []
        if votes >= self.min_votes and top is not self.current:
            if self.current is not Gesture.NONE:
                events.append(GestureEvent(EventType.END, self.current, now - self.since))
            self.current, self.since = top, now
            if top is not Gesture.NONE:
                events.append(GestureEvent(EventType.START, top, 0.0))
        elif self.current is not Gesture.NONE:
            events.append(GestureEvent(EventType.HOLD, self.current, now - self.since))
        return events
