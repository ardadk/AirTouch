"""YAML yapılandırmasını tip denetimli dataclass'lara yükler.

Varsayılan değerler kodda değil yalnızca `config/default.yaml` içindedir (tek doğruluk kaynağı).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


@dataclass
class CaptureConfig:
    source: int | str
    width: int
    height: int
    mirror: bool
    fps: float
    threaded: bool


@dataclass
class PreprocessConfig:
    blur: str
    blur_ksize: int
    roi: list[float]


@dataclass
class SegmentationConfig:
    method: str
    ycrcb_lower: list[int]
    ycrcb_upper: list[int]
    hsv_lower: list[int]
    hsv_upper: list[int]
    backproject_threshold: int
    backproject_disc: int
    use_manual: bool


@dataclass
class CalibrationConfig:
    hist_file: str
    bins: list[int]
    box_size: int
    box_grid: list[int]
    box_area: list[float]
    use_manual: bool


@dataclass
class BackgroundConfig:
    enabled: bool
    history: int
    var_threshold: float
    warmup_frames: int
    learning_rate: float
    fg_dilate: int
    face_mask: bool
    face_every_n: int
    face_scale: float
    face_scale_factor: float
    face_min_neighbors: int
    face_min_size: int
    face_margin: float
    face_neck: float


@dataclass
class MorphologyConfig:
    median_ksize: int
    open_ksize: int
    close_ksize: int
    min_hand_area: int
    fill_holes: bool
    wrist_cut: bool
    wrist_ratio: float
    use_manual: bool


@dataclass
class ContourConfig:
    approx_epsilon_ratio: float


@dataclass
class FeaturesConfig:
    defect_min_depth_ratio: float
    defect_max_angle_deg: float
    defect_centroid_margin: float
    one_finger_ratio: float


@dataclass
class GesturesConfig:
    window: int
    min_votes: int
    fist_min_solidity: float
    finger_map: dict[int, str]


@dataclass
class TrackingConfig:
    active_rect: list[float]
    min_cutoff: float
    beta: float
    d_cutoff: float
    dead_zone_px: float
    screen_margin_px: int
    click_rewind_ms: float


@dataclass
class ControllerConfig:
    dry_run: bool
    toggle_key: str
    click_cooldown_ms: float
    drag_hold_ms: float
    scroll_step_px: float
    scroll_amount: int
    scroll_invert: bool
    press_slop_px: float
    motor_hz: float
    motor_gain: float
    reset_hold_ms: float
    swipe_px: float
    swipe_window_ms: float
    swipe_cooldown_ms: float
    swipe_reverse_block_ms: float
    swipe_left_keys: dict[str, list[str]]  # sys.platform → tuşlar
    swipe_right_keys: dict[str, list[str]]
    actions: dict[str, str]


@dataclass
class VisualizeConfig:
    tile_width: int
    mosaic_cols: int
    figures_dir: str


@dataclass
class LandmarkConfig:
    model_file: str
    min_detection_confidence: float
    min_presence_confidence: float
    min_tracking_confidence: float
    finger_extended_deg: float
    pinch_enter: float
    pinch_exit: float
    pinch_min_reach: float
    pinch_hold_min_reach: float
    fist_max_reach: float
    pinch_pinky_margin: float
    pinch_pinky_min_reach: float
    window: int
    min_votes: int
    confirm_ms: dict[str, float]
    scroll_anchor: str
    tracking: TrackingConfig
    actions: dict[str, str]


@dataclass
class Config:
    tracker: str
    capture: CaptureConfig
    preprocess: PreprocessConfig
    segmentation: SegmentationConfig
    calibration: CalibrationConfig
    background: BackgroundConfig
    morphology: MorphologyConfig
    contour: ContourConfig
    features: FeaturesConfig
    gestures: GesturesConfig
    tracking: TrackingConfig
    controller: ControllerConfig
    landmark: LandmarkConfig
    visualize: VisualizeConfig


def _build(cls: type, data: dict) -> typing.Any:
    """Sözlüğü iç içe dataclass'a çevirir; eksik/bilinmeyen anahtarda hata verir."""
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    missing = names - set(data)
    if unknown or missing:
        raise ValueError(f"{cls.__name__}: bilinmeyen={sorted(unknown)} eksik={sorted(missing)}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name in names:
        t = hints[name]
        kwargs[name] = _build(t, data[name]) if is_dataclass(t) else data[name]
    return cls(**kwargs)


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """YAML dosyasını okuyup `Config` döndürür."""
    with open(path, encoding="utf-8") as f:
        return _build(Config, yaml.safe_load(f))


def resolve_path(p: str | Path) -> Path:
    """Göreli yolları depo köküne göre çözer."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
