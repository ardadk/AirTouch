import pytest

from handctrl.config import _build, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg.controller.dry_run is True  # güvenlik: kontrol kapalı başlar
    assert cfg.gestures.finger_map[1] == "POINT"


def test_unknown_key_rejected():
    from handctrl.config import ContourConfig

    with pytest.raises(ValueError):
        _build(ContourConfig, {"approx_epsilon_ratio": 0.1, "typo": 1})
