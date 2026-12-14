"""YCrCb vs HSV vs histogram geri izdüşümü: aynı karelerde ten maskelerini yan yana kaydeder.

Kullanım:
    python experiments/compare_color_spaces.py                       # tests/data/*.png
    python experiments/compare_color_spaces.py data/raw/x.mp4 --every 30
    python experiments/compare_color_spaces.py foto.jpg --hist config/skin_hist.npy

Geri izdüşüm için kalibrasyon histogramı (--calibrate ile kaydedilen) yoksa, her karenin
kalibrasyon kutularından anında öğrenilir (elin kutuların üstünde olduğu varsayılır).
Çıktı: docs/figures/karsilastirma_<ad>.png (girdi | YCrCb | HSV | geri izdüşüm | olasılık).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from handctrl.calibration import compute_skin_hist, load_hist, normalize_hist, sample_boxes
from handctrl.capture import IMAGE_EXTS, imread
from handctrl.config import ROOT, load_config, resolve_path
from handctrl.preprocess import preprocess
from handctrl.segmentation import back_project, skin_mask_hsv, skin_mask_ycrcb
from handctrl.visualize import imwrite, mosaic


def frames(paths: list[Path], every: int):
    for p in paths:
        if p.suffix.lower() in IMAGE_EXTS:
            yield p.stem, imread(p)
            continue
        cap = cv2.VideoCapture(str(p))
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % every == 0:
                yield f"{p.stem}_{i:05d}", cv2.flip(f, 1)  # kayıtlar ham; uygulama gibi aynala
            i += 1
        cap.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("inputs", nargs="*", type=Path)
    ap.add_argument("--hist", type=Path, help="kalibrasyon histogramı (.npy)")
    ap.add_argument("--every", type=int, default=30, help="videoda her n karede bir")
    args = ap.parse_args(argv)

    cfg = load_config()
    s = cfg.segmentation
    inputs = args.inputs or sorted((ROOT / "tests" / "data").glob("*.png"))
    fixed_hist = load_hist(args.hist or cfg.calibration.hist_file)
    out_dir = resolve_path(cfg.visualize.figures_dir)
    for name, frame in frames(inputs, args.every):
        img, roi = preprocess(frame, cfg.preprocess, cfg.capture.width, cfg.capture.height)
        hist = fixed_hist
        if hist is None:
            boxes = sample_boxes(roi, cfg.calibration)
            hist = normalize_hist(compute_skin_hist(img, boxes, cfg.calibration.bins))
        prob = back_project(img, hist, s.backproject_disc)
        _, bp = cv2.threshold(prob, s.backproject_threshold, 255, cv2.THRESH_BINARY)
        tiles = {
            "girdi": img,
            "YCrCb": skin_mask_ycrcb(img, s.ycrcb_lower, s.ycrcb_upper),
            "HSV": skin_mask_hsv(img, s.hsv_lower, s.hsv_upper),
            "geri izdusum": bp,
            "olasilik": prob,
        }
        out = out_dir / f"karsilastirma_{name}.png"
        imwrite(out, mosaic(tiles, cfg.visualize.tile_width, len(tiles)))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
