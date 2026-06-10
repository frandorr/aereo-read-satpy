"""Tests for the ReadSatpy Reader plugin."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr

from aereo.read_satpy.core import ReadSatpy
from aereo.interfaces import ExtractionTask


def _make_task() -> ExtractionTask:
    task = MagicMock(spec=ExtractionTask)
    return task


def test_read_satpy_is_reader_subclass() -> None:
    from aereo.interfaces import Reader

    assert issubclass(ReadSatpy, Reader)


def test_read_satpy_default_fields() -> None:
    reader = ReadSatpy()
    assert reader.reader is None
    assert reader.calibration == "*"
    assert reader.wishlist is None
    assert reader.downloader is None
    assert reader.download_workers == 1


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_returns_dataset(mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_resampled = MagicMock()
    mock_resampled.to_xarray_dataset.return_value = xr.Dataset(
        {"I01": xr.DataArray(np.zeros((2, 2)), dims=("y", "x"))}
    )
    mock_scene.resample.return_value = mock_resampled
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = ["/tmp/local_file.nc"]
    mock_extract.return_value = ["/tmp/local_file.nc"]

    task = _make_task()
    reader = ReadSatpy(wishlist=["I01"], reader="viirs_l1b")
    ds = reader(task)

    assert isinstance(ds, xr.Dataset)
    assert "I01" in ds.data_vars
    mock_download.assert_called_once()
    mock_extract.assert_called_once_with(["/tmp/local_file.nc"])
    mock_scene_cls.assert_called_once_with(filenames=["/tmp/local_file.nc"], reader="viirs_l1b", reader_kwargs=None)
    mock_scene.load.assert_called_once_with(
        ["I01"],
        calibration="*",
        resolution="*",
        polarization="*",
        level="*",
        modifiers="*",
        generate=True,
    )
    mock_resampled.to_xarray_dataset.assert_called_once_with(datasets=None)


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_forwards_download_workers(mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.to_xarray_dataset.return_value = xr.Dataset()
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = []
    mock_extract.return_value = []

    task = _make_task()
    reader = ReadSatpy(download_workers=4)
    reader(task)

    call_kwargs = mock_download.call_args.kwargs
    assert call_kwargs["download_workers"] == 4


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_raises_on_missing_reader_dependency(
    mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock
) -> None:
    """A clear RuntimeError is raised when a satpy reader dependency is missing."""
    mock_scene_cls.side_effect = ValueError(
        "Problem with [...]/viirs_l1b.yaml\n"
        "while constructing a Python object\n"
        "cannot find module 'satpy.readers.viirs_l1b' "
        "(No module named 'netCDF4')\n"
        "Don't know how to open the following files: {'/tmp/fake.h5'}\n"
        "ValueError: No supported files found"
    )

    mock_download.return_value = ["/tmp/fake.h5"]
    mock_extract.return_value = ["/tmp/fake.h5"]

    task = _make_task()
    reader = ReadSatpy(reader="viirs_l1b")

    with pytest.raises(RuntimeError, match="requires netCDF4"):
        reader(task)


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_raises_on_empty_datasets(
    mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock
) -> None:
    """A clear ValueError is raised when satpy loads zero datasets."""
    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = []
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = ["/tmp/fake.h5"]
    mock_extract.return_value = ["/tmp/fake.h5"]

    task = _make_task()
    reader = ReadSatpy(reader="viirs_l1b", calibration="counts", wishlist=["I04"])

    with pytest.raises(ValueError, match="loaded zero datasets"):
        reader(task)
