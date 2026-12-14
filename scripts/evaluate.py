"""Değerlendirme: hareket başına doğruluk, karışıklık matrisi, FPS ve kare başına gecikme.

Kullanım:
    python scripts/evaluate.py               # data/labels/*.csv içindeki etiketli videolar
    python scripts/evaluate.py --synthetic   # kamera/veri olmadan sentetik kareler

Çıktılar: docs/figures/ altına grafikler ve örnek kareler, docs/results.md.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from handctrl.app import Pipeline  # noqa: E402
from handctrl.capture import FrameSource  # noqa: E402
from handctrl.config import ROOT, Config, load_config, resolve_path  # noqa: E402
from handctrl.gestures import GestureFilter, classify  # noqa: E402
from handctrl.synthetic import hand_frame, random_hand_kwargs  # noqa: E402
from handctrl.types import Gesture  # noqa: E402
from handctrl.visualize import draw_overlay, imwrite, mosaic, save_steps  # noqa: E402

ORDER = [Gesture.POINT, Gesture.FIST, Gesture.TWO, Gesture.THREE, Gesture.PALM, Gesture.NONE]
FINGERS = {Gesture.POINT: 1, Gesture.FIST: 0, Gesture.TWO: 2, Gesture.THREE: 3, Gesture.PALM: 5}

# Grafik renkleri: tek tonlu mavi (sıralı), metin ve ızgara mürekkepleri
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

Sequence = tuple[str, Gesture, Iterator[np.ndarray]]


def labeled_sequences(label_dir: Path, cfg: Config) -> list[Sequence]:
    """record_dataset.py çıktısı: her CSV satırı video,frame,label (video başına tek hareket)."""
    by_video: dict[str, Gesture] = {}
    for csv_path in sorted(label_dir.glob("*.csv")):
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                by_video[row["video"]] = Gesture(row["label"])

    def frames(video: str) -> Iterator[np.ndarray]:
        c = cfg.capture
        src = FrameSource(str(resolve_path(video)), c.width, c.height, c.mirror)
        try:
            while (frame := src.read()) is not None:
                yield frame
        finally:
            src.release()

    return [(Path(v).stem, g, frames(v)) for v, g in by_video.items()]


def synthetic_sequences(per_class: int, length: int, seed: int) -> list[Sequence]:
    """Her hareket için `per_class` dizi; dizi içinde el konumu birkaç piksel titrer."""
    rng = np.random.default_rng(seed)

    def frames(g: Gesture, kw: dict) -> Iterator[np.ndarray]:
        cx, cy = kw["center"]
        for _ in range(length):
            dx, dy = rng.integers(-3, 4, size=2)
            jitter = {**kw, "center": (cx + int(dx), cy + int(dy))}
            fingers = FINGERS.get(g)
            yield hand_frame(fingers, rng, **(jitter if fingers is not None else {}))

    return [
        (f"sentetik_{g.value}_{i}", g, frames(g, random_hand_kwargs(rng)))
        for g in ORDER
        for i in range(per_class)
    ]


def evaluate(sequences: list[Sequence], cfg: Config, skip: int, out_dir: Path) -> dict:
    """Her diziyi sıfırdan boru hattı + zamansal filtreyle işler; ilk `skip` kare sayılmaz
    (geçiş ve filtre ısınması)."""
    for old in out_dir.glob("adimlar_palm_*.png"):
        old.unlink()  # adım listesi config'e göre değişir; eski numaralar karışmasın
    y_true, y_raw, y_filt, latency = [], [], [], []
    stages: dict[str, list[float]] = defaultdict(list)
    examples: dict[Gesture, np.ndarray] = {}
    for _name, label, frames in sequences:
        pipe = Pipeline(cfg)
        gf = GestureFilter(cfg.gestures.window, cfg.gestures.min_votes)
        for i, frame in enumerate(frames):
            t0 = time.perf_counter()
            r = pipe.process(frame)
            raw = classify(r.features, cfg.gestures)
            gf.update(raw, i / 30)
            ms = (time.perf_counter() - t0) * 1000
            if i < skip:
                continue
            y_true.append(label)
            y_raw.append(raw)
            y_filt.append(gf.current)
            latency.append(ms)
            for k, v in r.timings_ms.items():
                stages[k].append(v)
            if label not in examples and gf.current is label:
                examples[label] = draw_overlay(r, [f"{label.value}"])
                if label is Gesture.PALM:
                    v = cfg.visualize
                    save_steps(r.steps, out_dir, "adimlar_palm")
                    imwrite(out_dir / "adimlar_mozaik.png", mosaic(r.steps, v.tile_width, 4))
    for g, img in examples.items():
        imwrite(out_dir / f"ornek_{g.value}.png", img)
    return {
        "y_true": y_true,
        "y_raw": y_raw,
        "y_filt": y_filt,
        "latency": latency,
        "stages": stages,
    }


def confusion(y_true: list[Gesture], y_pred: list[Gesture]) -> np.ndarray:
    idx = {g: i for i, g in enumerate(ORDER)}
    m = np.zeros((len(ORDER), len(ORDER)), int)
    for t, p in zip(y_true, y_pred, strict=True):
        m[idx[t], idx[p]] += 1
    return m


def per_class_acc(y_true: list[Gesture], y_pred: list[Gesture]) -> dict[Gesture, float]:
    out = {}
    for g in ORDER:
        sel = [p for t, p in zip(y_true, y_pred, strict=True) if t is g]
        out[g] = sum(p is g for p in sel) / len(sel) if sel else float("nan")
    return out


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_confusion(m: np.ndarray, path: Path, suffix: str) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    labels = [g.value for g in ORDER]
    ax.set_xticks(range(len(ORDER)), labels, rotation=30, color=INK2)
    ax.set_yticks(range(len(ORDER)), labels, color=INK2)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            if m[i, j]:
                color = "#ffffff" if norm[i, j] > 0.55 else INK
                ax.text(
                    j,
                    i,
                    f"{norm[i, j]:.2f}\n({m[i, j]})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=color,
                )
    ax.set_xlabel("Tahmin (zamansal filtre sonrası)", color=INK2)
    ax.set_ylabel("Gerçek etiket", color=INK2)
    ax.set_title(f"Karışıklık matrisi{suffix}", color=INK, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="satır oranı")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(raw: dict, filt: dict, path: Path, suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(ORDER))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, [raw[g] for g in ORDER], w, color=ORANGE, label="Ham (tek kare)")
    ax.bar(x + w / 2 + 0.01, [filt[g] for g in ORDER], w, color=BLUE, label="Çoğunluk oylaması")
    ax.set_xticks(x, [g.value for g in ORDER])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Doğruluk (duyarlılık)", color=INK2)
    ax.set_title(f"Hareket başına doğruluk{suffix}", color=INK, loc="left")
    ax.legend(frameon=False, loc="lower left", labelcolor=INK2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_latency(latency: list[float], path: Path, suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(latency, bins=40, color=BLUE, edgecolor="#ffffff", linewidth=0.8)
    mean = float(np.mean(latency))
    ax.axvline(mean, color=INK, linewidth=1)
    ax.text(mean, ax.get_ylim()[1] * 0.95, f"  ortalama {mean:.1f} ms", color=INK, va="top")
    ax.set_xlabel("Kare başına işlem süresi (ms)", color=INK2)
    ax.set_ylabel("Kare sayısı", color=INK2)
    ax.set_title(f"Gecikme dağılımı{suffix}", color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stages(stages: dict[str, list[float]], path: Path, suffix: str) -> None:
    names = list(stages)
    means = [float(np.mean(stages[n])) for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh(names[::-1], means[::-1], color=BLUE, height=0.6)
    for i, v in enumerate(means[::-1]):
        ax.text(v, i, f" {v:.2f}", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Ortalama süre (ms)", color=INK2)
    ax.set_title(f"Boru hattı adımlarının süresi{suffix}", color=INK, loc="left")
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_markdown(res: dict, path: Path, source: str, figures: Path) -> None:
    yt, yr, yf, lat = res["y_true"], res["y_raw"], res["y_filt"], res["latency"]
    acc_raw = np.mean([a is b for a, b in zip(yt, yr, strict=True)])
    acc_filt = np.mean([a is b for a, b in zip(yt, yf, strict=True)])
    pr, pf = per_class_acc(yt, yr), per_class_acc(yt, yf)
    rel = Path(os.path.relpath(figures, path.parent)).as_posix()
    lines = [
        "# Değerlendirme sonuçları",
        "",
        f"Kaynak: **{source}**, {len(yt)} kare. `python scripts/evaluate.py"
        f"{' --synthetic' if 'sentetik' in source else ''}` ile yeniden üretilir.",
        "",
        "| Ölçüt | Değer |",
        "|---|---|",
        f"| Genel doğruluk (ham, tek kare) | {acc_raw:.3f} |",
        f"| Genel doğruluk (çoğunluk oylaması) | {acc_filt:.3f} |",
        f"| Ortalama gecikme | {np.mean(lat):.2f} ms |",
        f"| %95 gecikme | {np.percentile(lat, 95):.2f} ms |",
        f"| İşlem hızı (1000 / ortalama gecikme) | {1000 / np.mean(lat):.1f} FPS |",
        "",
        "| Hareket | Kare | Ham doğruluk | Filtreli doğruluk |",
        "|---|---|---|---|",
    ]
    for g in ORDER:
        n = sum(t is g for t in yt)
        lines.append(f"| {g.value} | {n} | {pr[g]:.3f} | {pf[g]:.3f} |")
    lines += ["", "| Adım | Ortalama (ms) |", "|---|---|"]
    lines += [f"| {k} | {np.mean(v):.2f} |" for k, v in res["stages"].items()]
    lines += [
        "",
        f"![Karışıklık matrisi]({rel}/confusion_matrix.png)",
        f"![Hareket başına doğruluk]({rel}/per_class_accuracy.png)",
        f"![Gecikme]({rel}/latency_hist.png)",
        f"![Adım süreleri]({rel}/stage_timings.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--synthetic", action="store_true", help="sentetik veriyle değerlendir")
    p.add_argument("--labels", type=Path, default=ROOT / "data" / "labels")
    p.add_argument("--per-class", type=int, default=8, help="sentetik: hareket başına dizi")
    p.add_argument("--length", type=int, default=40, help="sentetik: dizi uzunluğu (kare)")
    p.add_argument("--skip", type=int, default=10, help="her dizinin başında sayılmayan kare")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-md", type=Path, default=ROOT / "docs" / "results.md")
    args = p.parse_args(argv)

    cfg = load_config()
    cfg.background.face_mask = cfg.background.face_mask and not args.synthetic  # yüz yok
    figures = resolve_path(cfg.visualize.figures_dir)
    if args.synthetic:
        seqs = synthetic_sequences(args.per_class, args.length, args.seed)
        source, suffix = "sentetik veri", " (sentetik veri)"
    else:
        seqs = labeled_sequences(args.labels, cfg)
        if not seqs:
            print(
                f"{args.labels} içinde etiket yok. Önce: python scripts/record_dataset.py "
                "(veya --synthetic)"
            )
            return 1
        source, suffix = f"etiketli videolar ({len(seqs)} adet)", ""

    res = evaluate(seqs, cfg, args.skip, figures)
    yt, yf = res["y_true"], res["y_filt"]
    plot_confusion(confusion(yt, yf), figures / "confusion_matrix.png", suffix)
    plot_per_class(
        per_class_acc(yt, res["y_raw"]),
        per_class_acc(yt, yf),
        figures / "per_class_accuracy.png",
        suffix,
    )
    plot_latency(res["latency"], figures / "latency_hist.png", suffix)
    plot_stages(res["stages"], figures / "stage_timings.png", suffix)
    write_markdown(res, args.out_md, source, figures)
    print(args.out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
