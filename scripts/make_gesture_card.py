"""Landmark modu hareket kartı (SVG): hangi el hareketi ne yapar, nasıl yapılır.

Değerler (bekleme süreleri, yön) config/default.yaml'dan okunur; ayar değişince betik
yeniden çalıştırılarak kart güncellenir:

    python scripts/make_gesture_card.py            # depo kökünde hareketler_landmark.svg
"""

from __future__ import annotations

import argparse
from html import escape

from handctrl.config import load_config, resolve_path

SKIN, SKIN_DARK, ARM = "#D09878", "#B97F60", "#F1DFD4"
INK, MUTED, BLUE, RED, YELLOW = "#1A1A1A", "#666666", "#2A7FE0", "#E0302E", "#F7C600"
FINGER_W = 19

# El modeli (sağ el, kameraya bakan avuç, ayna görüntü: başparmak solda). Yerel koordinat:
# avuç üst kenarının ortası (0, 0), y aşağı doğru artar.
BASES = {"index": (-31, 6), "middle": (-10, 0), "ring": (11, 2), "pinky": (31, 12)}
EXTENDED = {"index": (-40, -92), "middle": (-12, -104), "ring": (15, -96), "pinky": (43, -66)}
THUMB_BASE = (-38, 58)


def finger(points: list[tuple[float, float]], color: str = SKIN) -> str:
    """Parmak: kalın, uçları yuvarlak bir kırık çizgi."""
    d = " ".join(f"{x:.0f},{y:.0f}" for x, y in points)
    return (
        f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{FINGER_W}" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def curled(name: str) -> str:
    """Avuca kıvrık parmak: avucun üstünde kısa bir boğum."""
    x, y = BASES[name]
    return finger([(x, y + 2), (x, y - 12)], SKIN_DARK)


def hand(
    fingers: dict[str, list[tuple[float, float]] | None],
    thumb: list[tuple[float, float]],
    dots: list[tuple[float, float, str]] = (),
    thumb_front: bool = False,
) -> str:
    """El çizimi. `fingers[name]` None ise parmak kıvrık; liste ise o noktalardan geçer.

    `thumb_front`: başparmak avucun önünden geçiyor; ayırt edilsin diye koyu tonla çizilir.
    """
    parts = [
        f'<rect x="-28" y="78" width="56" height="70" fill="{ARM}"/>',  # bilek / kol
    ]
    for name in ("index", "middle", "ring", "pinky"):
        pts = fingers.get(name)
        parts.append(curled(name) if pts is None else finger([BASES[name], *pts]))
    parts.append('<rect x="-46" y="-4" width="92" height="90" rx="30" fill="' + SKIN + '"/>')
    parts.append(finger([THUMB_BASE, *thumb], SKIN_DARK if thumb_front else SKIN))
    for x, y, color in dots:
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="8" fill="{color}" stroke="#333" stroke-width="1.5"/>'
        )
    return "".join(parts)


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = BLUE) -> str:
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="5" '
        f'stroke-linecap="round" marker-end="url(#ok)"/>'
    )


def text(x: float, y: float, s: str, size: int, color: str = INK, weight: str = "normal") -> str:
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
        f'text-anchor="middle">{escape(s)}</text>'
    )


def card(cx: float, top: float, title: str, code: str, drawing: str, action: str, how: list[str]):
    """Tek hareket kartı: başlık, kod adı, çizim, eylem ve 2-3 satır açıklama."""
    out = [
        text(cx, top + 34, title, 30, weight="bold"),
        text(cx, top + 62, code, 17, MUTED),
        f'<g transform="translate({cx},{top + 200})">{drawing}</g>',
        text(cx, top + 395, action, 25, weight="bold"),
    ]
    out += [text(cx, top + 428 + 24 * i, line, 18, MUTED) for i, line in enumerate(how)]
    return "".join(out)


def build(cfg_path: str | None = None) -> str:
    cfg = load_config(cfg_path) if cfg_path else load_config()
    lm, ctrl = cfg.landmark, cfg.controller
    confirm = lm.confirm_ms
    right_ms = int(confirm.get("PINCH_PINKY", 0))
    fist_ms = int(confirm.get("FIST", 0))
    up_down = (
        [
            "Yumruk yapıp ~" + f"{fist_ms} ms tutun, eli",
            "bilekten oynatın: el aşağı →",
            "sayfa yukarı, el yukarı → aşağı.",
        ]
        if ctrl.scroll_invert
        else [
            "Yumruk yapıp ~" + f"{fist_ms} ms tutun, eli",
            "bilekten oynatın: el yukarı →",
            "sayfa yukarı, el aşağı → aşağı.",
        ]
    )

    pointer = (BASES["index"][0], BASES["index"][1], YELLOW)  # imleç: işaret kökü
    tucked = [(-12, 40), (8, 30)]  # avucun önünden geçen başparmak

    point = hand({"index": [EXTENDED["index"]]}, tucked, [pointer], thumb_front=True)
    pinch = hand(
        {"index": [(-48, -48), (-70, -28)]},
        [(-78, 20), (-72, -22)],
        [pointer, (-71, -25, RED)],
    )
    pinky = hand(
        {
            "index": [EXTENDED["index"]],
            "middle": [EXTENDED["middle"]],
            "ring": [EXTENDED["ring"]],
            "pinky": [(44, -24), (24, 6)],
        },
        [(-6, 46), (20, 12)],
        [(22, 9, RED)],
        thumb_front=True,
    )
    fist = (
        hand({}, [(-14, 36), (14, 20)], thumb_front=True)
        + arrow(92, 30, 92, -40)
        + arrow(92, 90, 92, 160)
    )
    swipe = (
        hand({n: [EXTENDED[n]] for n in EXTENDED}, [(-78, 30), (-96, -6)])
        + arrow(-120, 130, -175, 130)
        + arrow(120, 130, 175, 130)
    )

    sw = "Ctrl+Win+←/→ (Windows), Ctrl+←/→ (macOS)"
    W, H, COLS = 1500, 1290, 3
    cells = [
        (
            "İşaret parmağı",
            "POINT",
            point,
            "İmleci taşı",
            [
                "Yalnız işaret parmağı açık.",
                "İmleç işaret kökünü (sarı) izler;",
                "çimdik yaparken kaymaz.",
            ],
        ),
        (
            "Başparmak + işaret",
            "PINCH",
            pinch,
            "Tık · çift tık · sürükle",
            [
                "Başparmak ile işaret ucunu",
                "birleştir = bas, ayır = bırak.",
                "Birleşikken eli oynat = sürükle.",
            ],
        ),
        (
            "Başparmak + serçe",
            "PINCH_PINKY",
            pinky,
            "Sağ tık",
            [
                "Başparmak serçe ucuna değer,",
                f"diğer üç parmak açık; ~{right_ms} ms tut.",
                "Bir kez tıklar.",
            ],
        ),
        ("Yumruk", "FIST", fist, "Sayfayı kaydır", up_down),
        (
            "Açık avuç",
            "PALM",
            swipe,
            "Masaüstü geçişi",
            [
                "Açık avucu hızlıca sağa/sola savur.",
                "El sola → sağdaki masaüstü.",
                sw,
            ],
        ),
    ]
    rows = []
    cw = W / COLS
    for i, (title, code, drawing, action, how) in enumerate(cells):
        cx = cw * (i % COLS) + cw / 2
        top = 120 + (i // COLS) * 560
        rows.append(card(cx, top, title, code, drawing, action, how))

    # 6. hücre: kısayollar ve güvenlik
    cx, top = cw * 2 + cw / 2, 120 + 560
    tips = [
        ("c", "fare kontrolünü aç / kapat"),
        ("d", "ara adımları göster"),
        ("q", "çıkış"),
    ]
    box = [
        f'<rect x="{cx - 210}" y="{top + 10}" width="420" height="500" rx="18" '
        f'fill="#F6F7F9" stroke="#DDD"/>',
        text(cx, top + 52, "Başlarken", 28, weight="bold"),
    ]
    for j, (key, desc) in enumerate(tips):
        y = top + 105 + 52 * j
        box.append(
            f'<rect x="{cx - 170}" y="{y - 26}" width="38" height="38" rx="7" fill="#fff" '
            f'stroke="#999"/>'
        )
        box.append(text(cx - 151, y, key, 20, weight="bold"))
        box.append(
            f'<text x="{cx - 115}" y="{y}" font-size="19" fill="{INK}">{escape(desc)}</text>'
        )
    notes = [
        "Kontrol kapalı başlar (deneme modu).",
        "Fareyi ekran köşesine götürmek",
        "kontrolü anında durdurur (FAILSAFE).",
        "Elini görüntüdeki gri kare içinde tut;",
        "kare ekranın tamamına eşlenir.",
        "İki / üç parmak bilerek boş bırakıldı:",
        "komşu pozlarla karışmasın.",
    ]
    box += [text(cx, top + 290 + 28 * k, s, 17, MUTED) for k, s in enumerate(notes)]
    rows.append("".join(box))

    legend_y = H - 30
    legend = [
        f'<circle cx="430" cy="{legend_y - 6}" r="9" fill="{YELLOW}" stroke="#333"/>',
        f'<text x="448" y="{legend_y}" font-size="19" fill="{MUTED}">imleci süren nokta</text>',
        f'<circle cx="680" cy="{legend_y - 6}" r="9" fill="{RED}" stroke="#333"/>',
        f'<text x="698" y="{legend_y}" font-size="19" fill="{MUTED}">temas noktası</text>',
        f'<line x1="890" y1="{legend_y - 6}" x2="940" y2="{legend_y - 6}" stroke="{BLUE}" '
        'stroke-width="5" marker-end="url(#ok)"/>',
        f'<text x="955" y="{legend_y}" font-size="19" fill="{MUTED}">el hareketi</text>',
    ]

    title = "HandCtrl hareketleri · yapay zekâ el takibi (varsayılan mod)"
    sub = (
        "Avuç kameraya dönük, elini gri karede tut. Kontrolü 'c' ile aç. "
        "Görüntü aynalıdır: el sağa gidince imleç de sağa gider."
    )
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
        '<defs><marker id="ok" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="4" '
        'markerHeight="4" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{BLUE}"/></marker></defs>',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="40" y="58" font-size="38" font-weight="bold" fill="{INK}">'
        f"{escape(title)}</text>",
        f'<text x="40" y="94" font-size="20" fill="{MUTED}">{escape(sub)}</text>',
    ]
    return "\n".join([*head, *rows, *legend, "</svg>"]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="hareketler_landmark.svg")
    a = ap.parse_args()
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(a.config), encoding="utf-8")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
