"""CLI giriş noktası: `python -m handctrl`."""

from __future__ import annotations

import argparse
from pathlib import Path

from handctrl.config import DEFAULT_CONFIG, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="handctrl",
        description="Web kamerasıyla el hareketi tanıma ve bilgisayar kontrolü.",
        epilog="Tuşlar: q/ESC çıkış, c kontrolü aç/kapa, d ara adımlar, s adımları kaydet, "
        "b arka planı sıfırla.",
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML yapılandırma")
    p.add_argument("--video", help="kamera yerine video veya görüntü dosyası")
    p.add_argument("--camera", type=int, help="kamera indeksi (varsayılan config)")
    p.add_argument(
        "--tracker",
        choices=["landmark", "classic"],
        help="landmark: yapay zekâ el modeli; classic: ten rengi hattı (varsayılan config)",
    )
    p.add_argument("--debug", action="store_true", help="ara adımları mozaik pencerede göster")
    p.add_argument("--calibrate", action="store_true", help="önce ten rengi kalibrasyonu yap")
    p.add_argument(
        "--save-steps", action="store_true", help="el bulunan ilk karenin adımlarını kaydet"
    )
    p.add_argument("--method", choices=["ycrcb", "hsv", "backproject"], help="segmentasyon")
    p.add_argument("--manual", action="store_true", help="elle yazılmış NumPy sürümlerini kullan")
    p.add_argument("--background", action="store_true", help="MOG2 arka plan çıkarmayı aç")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.video is not None:
        cfg.capture.source = args.video
    elif args.camera is not None:
        cfg.capture.source = args.camera
    # Ten rengi hattına özgü seçenekler, açıkça landmark istenmedikçe klasik modu seçer.
    classic_only = args.calibrate or args.method or args.manual or args.background
    if args.tracker:
        if args.tracker == "landmark" and classic_only:
            parser.error("--calibrate/--method/--manual/--background yalnızca --tracker classic")
        cfg.tracker = args.tracker
    elif classic_only or args.save_steps:
        cfg.tracker = "classic"
    if cfg.tracker not in ("landmark", "classic"):
        parser.error(f"config: bilinmeyen tracker: {cfg.tracker}")
    if args.method:
        cfg.segmentation.method = args.method
    if args.manual:
        cfg.segmentation.use_manual = cfg.morphology.use_manual = True
        cfg.calibration.use_manual = True
    if args.background:
        cfg.background.enabled = True

    from handctrl.app import run  # OpenCV yüklemesi --help'i yavaşlatmasın

    return run(cfg, debug=args.debug, save_steps=args.save_steps, calibrate=args.calibrate)


if __name__ == "__main__":
    raise SystemExit(main())
