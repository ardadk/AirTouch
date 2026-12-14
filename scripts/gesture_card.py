"""Hareket kartı: her hareketin nasıl yapıldığını gösteren tek PNG.

Kullanım:
    python scripts/gesture_card.py      # → docs/figures/hareketler.png

El çizimleri sentetik eldir; örtü, kusur ve parmak ucu işaretleri gerçek boru hattının
çıktısıdır (her panelin doğru sınıflandırıldığı da kontrol edilir).
"""

from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from handctrl.app import Pipeline  # noqa: E402
from handctrl.config import load_config, resolve_path  # noqa: E402
from handctrl.gestures import classify  # noqa: E402
from handctrl.synthetic import SKIN_BGR, hand_frame, hand_mask  # noqa: E402
from handctrl.types import Gesture  # noqa: E402

INK, INK2 = "#191919", "#666666"
HULL_BGR, DEFECT_BGR, TIP_BGR = (224, 125, 37), (48, 48, 220), (0, 200, 255)
ARM_BGR = (214, 224, 240)  # soluk ten: yok sayılan kol
TIP_USED = {Gesture.POINT, Gesture.TWO}  # parmak ucu yalnızca imleç ve kaydırmada kullanılır

# (hareket, parmak sayısı, el, eylem, nasıl yapılır)
CARDS = [
    (
        Gesture.POINT,
        1,
        "1 parmak",
        "İmleci taşı",
        "İşaret parmağını kaldırın. İmleç parmak ucunu (sarı) izler.",
    ),
    (
        Gesture.FIST,
        0,
        "Yumruk",
        "Sol tık / sürükle",
        "Yumruk yapınca bir kez tıklar. 0.8 sn tutarsanız sürükler, elinizi açınca bırakır.",
    ),
    (
        Gesture.TWO,
        2,
        "2 parmak (V)",
        "Kaydır",
        "İki parmağı açın, eli yukarı/aşağı götürün: sayfa aynı yöne kayar.",
    ),
    (
        Gesture.THREE,
        3,
        "3 parmak",
        "Sağ tık",
        "Üç parmağı açın. Harekete geçişte bir kez sağ tıklar.",
    ),
    (
        Gesture.PALM,
        5,
        "Açık avuç",
        "Duraklat",
        "Avucu açın (4 parmak da sayılır). Hiçbir eylem yapılmaz; dinlenme hareketi.",
    ),
]


def panel(pipe: Pipeline, gesture: Gesture, fingers: int) -> np.ndarray:
    """Beyaz zeminde el + boru hattının gördüğü örtü, kusurlar ve parmak ucu (RGB)."""
    frame = hand_frame(fingers, np.random.default_rng(0), noise_sigma=0, specks=0)
    r = pipe.process(frame)
    got = classify(r.features, pipe.cfg.gestures)
    assert got is gesture, f"{gesture.value} paneli {got.value} olarak sınıflandı"
    f, hc = r.features, r.contour

    full = hand_mask(fingers)
    img = np.full_like(frame, 255)
    img[full > 0] = ARM_BGR  # bilek kesiminin altı: boru hattı bu kısmı yok sayar
    img[r.mask > 0] = SKIN_BGR
    cv2.polylines(img, [hc.hull], True, HULL_BGR, 2, cv2.LINE_AA)
    for d in f.defects:
        if d.valid:
            cv2.circle(img, d.far, 7, DEFECT_BGR, -1, cv2.LINE_AA)
    if gesture in TIP_USED:
        cv2.circle(img, f.fingertip, 9, TIP_BGR, -1, cv2.LINE_AA)
        cv2.circle(img, f.fingertip, 9, (60, 60, 60), 1, cv2.LINE_AA)

    half = 150  # tüm paneller aynı ölçekte ve boyutta
    img = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(255,) * 3)
    x, y, w, _ = cv2.boundingRect(hc.contour)
    cx, y0 = x + w // 2 + half, y - 25 + half
    crop = img[y0 : y0 + 2 * half, cx - half : cx + half]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def main() -> int:
    cfg = load_config()
    cfg.background.face_mask = False
    pipe = Pipeline(cfg)

    fig, axes = plt.subplots(1, len(CARDS), figsize=(15, 5.6))
    for ax, (g, n, hand, action, how) in zip(axes, CARDS, strict=True):
        ax.imshow(panel(pipe, g, n))
        ax.set_axis_off()
        ax.text(
            0.5,
            1.10,
            g.value,
            transform=ax.transAxes,
            ha="center",
            fontsize=15,
            fontweight="bold",
            color=INK,
        )
        ax.text(0.5, 1.03, hand, transform=ax.transAxes, ha="center", fontsize=10.5, color=INK2)
        ax.text(
            0.5,
            -0.05,
            action,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=12.5,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            0.5,
            -0.15,
            textwrap.fill(how, 30),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.5,
            color=INK2,
            linespacing=1.4,
        )

    fig.suptitle(
        "HandCtrl hareketleri", x=0.012, ha="left", fontsize=17, fontweight="bold", color=INK
    )
    fig.text(
        0.012,
        0.905,
        "Elinizi görüntünün sağındaki gri kutuda tutun, kol alttan girsin. "
        "Bir hareket ~4 kare (0.13 sn) sabit kalınca algılanır. Kontrol 'c' ile açılır.",
        fontsize=10,
        color=INK2,
    )

    def mark(bgr: tuple, **kw) -> Line2D:
        return Line2D([], [], color=np.array(bgr[::-1]) / 255, **kw)

    handles = [
        mark(HULL_BGR, linewidth=2, label="dışbükey örtü"),
        mark(DEFECT_BGR, marker="o", linestyle="", markersize=8, label="parmak arası (kusur)"),
        mark(
            TIP_BGR,
            marker="o",
            linestyle="",
            markersize=9,
            markeredgecolor="#3c3c3c",
            label="parmak ucu (imleç, kaydırma)",
        ),
        mark(ARM_BGR, marker="s", linestyle="", markersize=10, label="kol: bilek kesimiyle atılır"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10,
        labelcolor=INK2,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.76, bottom=0.27, wspace=0.08)

    out = resolve_path(cfg.visualize.figures_dir) / "hareketler.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
