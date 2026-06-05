"""Tests for scene building helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from aereo.extract_satpy.scene import build_scene


@patch("aereo.extract_satpy.scene.Scene")
def test_build_scene_loads_and_validates(mock_scene_cls: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    scene = build_scene(["/tmp/f.nc"], reader="viirs_l1b", variables=["I01"], calibration="radiance")

    mock_scene_cls.assert_called_once_with(filenames=["/tmp/f.nc"], reader="viirs_l1b")
    mock_scene.load.assert_called_once_with(["I01"], calibration="radiance")
    assert scene is mock_scene


@patch("aereo.extract_satpy.scene.Scene")
def test_build_scene_auto_detects_reader(mock_scene_cls: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    build_scene(["/tmp/f.nc"], variables=["I01"])

    mock_scene_cls.assert_called_once_with(filenames=["/tmp/f.nc"])


@patch("aereo.extract_satpy.scene.Scene")
def test_build_scene_raises_on_missing_variable(mock_scene_cls: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I02"]
    mock_scene_cls.return_value = mock_scene

    with pytest.raises(ValueError, match="Requested dataset I01 not available"):
        build_scene(["/tmp/f.nc"], reader="viirs_l1b", variables=["I01"])


@patch("aereo.extract_satpy.scene.Scene")
def test_build_scene_loads_all_when_variables_none(mock_scene_cls: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01", "I02"]
    mock_scene_cls.return_value = mock_scene

    build_scene(["/tmp/f.nc"])

    mock_scene.load.assert_called_once_with(["I01", "I02"], calibration="counts")
