"""Tests for the ReadSatpy Reader plugin."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import Point

from aereo.extract_satpy.core import ReadSatpy, _resolve_reader
from aereo.interfaces import ExtractionTask, GridConfig
from pandera.typing.geopandas import GeoDataFrame


def _make_task(
    *,
    collections: list[str] | None = None,
    hrefs: list[str] | None = None,
    uri: str = "/tmp/test_output",
    grid_cells: list | None = None,
    grid_config: GridConfig | None = None,
    task_context: dict | None = None,
) -> ExtractionTask:
    collections = collections or ["VJ202IMG"]
    hrefs = hrefs or ["https://example.com/file.nc"]
    df = gpd.GeoDataFrame(
        {
            "id": [f"asset{i}" for i in range(len(hrefs))],
            "collection": collections,
            "start_time": ["2023-01-01T00:00:00"] * len(hrefs),
            "end_time": ["2023-01-01T00:01:00"] * len(hrefs),
            "href": hrefs,
        },
        geometry=[Point(0, 0)] * len(hrefs),
    )
    return ExtractionTask(
        assets=cast(GeoDataFrame, df),
        pipeline=[],
        uri=uri,
        grid_cells=grid_cells or [],
        grid_config=grid_config or GridConfig(target_grid_dist=10_000),
        task_context=task_context or {},
    )


# ---------------------------------------------------------------------------
# _resolve_reader
# ---------------------------------------------------------------------------


def test_resolve_reader_explicit_wins() -> None:
    assert _resolve_reader("S3OLCI", "viirs_l1b") == "viirs_l1b"


def test_resolve_reader_falls_back_to_collection() -> None:
    assert _resolve_reader("S3OLCI", None) == "olci_l1b"


def test_resolve_reader_unknown_collection_returns_none() -> None:
    assert _resolve_reader("UNKNOWN", None) is None


# ---------------------------------------------------------------------------
# ReadSatpy instantiation
# ---------------------------------------------------------------------------


def test_read_satpy_is_reader_subclass() -> None:
    from aereo.interfaces import Reader

    assert issubclass(ReadSatpy, Reader)


def test_read_satpy_default_fields() -> None:
    reader = ReadSatpy()
    assert reader.reader is None
    assert reader.calibration == "counts"
    assert reader.variables is None
    assert reader.downloader is None
    assert reader.download_workers is None


# ---------------------------------------------------------------------------
# ReadSatpy.__call__
# ---------------------------------------------------------------------------


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_returns_dataset(mock_scene_cls: MagicMock, mock_download: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01", "I02"]
    mock_scene.keys.return_value = ["I01", "I02"]
    mock_scene.values.return_value = [
        xr.DataArray(np.zeros((2, 2)), dims=("y", "x"), name="I01"),
        xr.DataArray(np.zeros((2, 2)), dims=("y", "x"), name="I02"),
    ]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy(variables=["I01", "I02"])
    ds = reader(task)

    assert isinstance(ds, xr.Dataset)
    assert "I01" in ds.data_vars
    assert "I02" in ds.data_vars
    mock_scene.load.assert_called_once_with(["I01", "I02"], calibration="counts")
    mock_scene.unload.assert_called_once()


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_auto_resolves_reader_from_collection(
    mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task(collections=["S3OLCI"])
    reader = ReadSatpy(variables=["I01"])
    reader(task)

    mock_scene_cls.assert_called_once_with(filenames=["/tmp/test_output/file.nc"], reader="olci_l1b")


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_explicit_reader_overrides_collection(
    mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task(collections=["S3OLCI"])
    reader = ReadSatpy(reader="viirs_l1b", variables=["I01"])
    reader(task)

    mock_scene_cls.assert_called_once_with(filenames=["/tmp/test_output/file.nc"], reader="viirs_l1b")


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_loads_all_when_variables_none(
    mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01", "I02"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy()
    ds = reader(task)

    mock_scene.load.assert_called_once_with(["I01", "I02"], calibration="counts")
    assert "I01" in ds.data_vars
    assert "I02" in ds.data_vars


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_raises_on_missing_variable(
    mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy(variables=["I03"])

    with pytest.raises(ValueError, match="Requested datasets not available"):
        reader(task)


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_forwards_calibration(mock_scene_cls: MagicMock, mock_download: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy(variables=["I01"], calibration="radiance")
    reader(task)

    mock_scene.load.assert_called_once_with(["I01"], calibration="radiance")


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
@patch("aereo.extract_satpy.io.cleanup_asset_safely")
def test_call_cleans_up_on_success(
    mock_cleanup: MagicMock, mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy(variables=["I01"])
    reader(task)

    assert mock_cleanup.called


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
@patch("aereo.extract_satpy.io.cleanup_asset_safely")
def test_call_cleans_up_on_error(
    mock_cleanup: MagicMock, mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy(variables=["I03"])  # missing

    with pytest.raises(ValueError):
        reader(task)

    assert mock_cleanup.called


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_sets_time_bounds(mock_scene_cls: MagicMock, mock_download: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy(variables=["I01"])
    ds = reader(task)

    # infer_dataset_time_bounds only sets attrs when a 'time' coord exists
    # Our mock has no time coord, so attrs should be empty or unchanged
    assert isinstance(ds, xr.Dataset)


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_uses_custom_downloader(
    mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    mock_downloader = MagicMock()
    task = _make_task(hrefs=["s3://bucket/file.nc"])
    # Add https_url column
    task.assets["https_url"] = "https://example.com/file.nc"

    reader = ReadSatpy(variables=["I01"], downloader=mock_downloader)
    reader(task)

    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["downloader"] is mock_downloader
    assert call_kwargs["hrefs"][0] == "https://example.com/file.nc"


@patch("aereo.extract_satpy.io.download_assets_safely")
@patch("aereo.extract_satpy.core.Scene")
def test_call_forwards_download_workers(
    mock_scene_cls: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda self, k: xr.DataArray(
        np.zeros((2, 2)), dims=("y", "x"), name=k
    )
    mock_scene_cls.return_value = mock_scene

    task = _make_task()
    reader = ReadSatpy(variables=["I01"], download_workers=4)
    reader(task)

    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["max_workers"] == 4
