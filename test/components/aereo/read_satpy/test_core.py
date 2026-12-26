"""Tests for the read_satpy Reader plugin."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr
from aereo.interfaces import ExtractionTask
from aereo.read_satpy.core import read_satpy
from aereo.registry import AereoRegistry
from pyresample.geometry import AreaDefinition


def _make_task() -> ExtractionTask:
    task = MagicMock(spec=ExtractionTask)
    return task


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_returns_dataset(mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock) -> None:
    mock_scene = MagicMock()
    mock_scene.to_xarray_dataset.return_value = xr.Dataset({"I01": xr.DataArray(np.zeros((2, 2)), dims=("y", "x"))})
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = ["/tmp/local_file.nc"]
    mock_extract.return_value = ["/tmp/local_file.nc"]

    task = _make_task()
    ds = read_satpy(task, wishlist=["I01"], reader="viirs_l1b")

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
    mock_scene.to_xarray_dataset.assert_called_once_with(datasets=None)


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_forwards_download_workers(
    mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock
) -> None:
    mock_scene = MagicMock()
    mock_scene.to_xarray_dataset.return_value = xr.Dataset()
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = []
    mock_extract.return_value = []

    task = _make_task()
    read_satpy(task, download_workers=4)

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

    with pytest.raises(RuntimeError, match="requires netCDF4"):
        read_satpy(task, reader="viirs_l1b")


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

    with pytest.raises(ValueError, match="loaded zero datasets"):
        read_satpy(task, reader="viirs_l1b", calibration="counts", wishlist=["I04"])


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_crops_swath_to_bbox(mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock) -> None:
    """Swath data are cropped to the task AOI bounding box."""
    from pyresample.geometry import SwathDefinition
    from shapely.geometry import Polygon

    # Build a 10×10 swath centred on 0° lon / 0° lat.
    lons = np.linspace(-5, 5, 10)
    lats = np.linspace(-5, 5, 10)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    swath = SwathDefinition(lons=lon_grid, lats=lat_grid)

    mock_ds = MagicMock()
    mock_ds.shape = (10, 10)
    mock_ds.attrs = {"area": swath}
    # Simulate a 2-D DataArray so ellipsis slicing works.
    mock_ds.__getitem__ = lambda self, idx: MagicMock(
        shape=(10, 10),
        attrs={"area": swath},
    )

    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["I01"]
    mock_scene.__getitem__ = lambda _, key: mock_ds
    mock_scene.keys.return_value = ["I01"]
    mock_scene.to_xarray_dataset.return_value = xr.Dataset({"I01": xr.DataArray(np.zeros((10, 10)), dims=("y", "x"))})
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = ["/tmp/fake.h5"]
    mock_extract.return_value = ["/tmp/fake.h5"]

    # Task covers a tiny AOI around (0, 0).
    aoi = Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)])
    task = _make_task()
    task.bbox = aoi.bounds  # type: ignore[misc]

    ds = read_satpy(task, reader="viirs_l1b", wishlist=["I01"])

    assert isinstance(ds, xr.Dataset)
    # The swath should have been cropped; verify the Scene was updated.
    assert mock_scene.__setitem__.called


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
@patch.object(AreaDefinition, "get_lonlats")
def test_call_crops_area_definition_without_full_lonlats(
    mock_get_lonlats: MagicMock,
    mock_scene_cls: MagicMock,
    mock_extract: MagicMock,
    mock_download: MagicMock,
) -> None:
    """AreaDefinition data are cropped without calling get_lonlats()."""
    from shapely.geometry import Polygon

    # 100×100 plate-carree area centered on 0° lon / 0° lat.
    area = AreaDefinition(
        area_id="test",
        description="test",
        proj_id="test",
        projection="epsg:4326",
        width=100,
        height=100,
        area_extent=(-10, -10, 10, 10),
    )

    mock_ds = MagicMock()
    mock_ds.shape = (100, 100)
    mock_ds.attrs = {"area": area}
    mock_ds.__getitem__ = lambda self, idx: MagicMock(
        shape=(100, 100),
        attrs={"area": area},
    )

    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["C01"]
    mock_scene.__getitem__ = lambda _, key: mock_ds
    mock_scene.keys.return_value = ["C01"]
    mock_scene.to_xarray_dataset.return_value = xr.Dataset({"C01": xr.DataArray(np.zeros((100, 100)), dims=("y", "x"))})
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = ["/tmp/fake.nc"]
    mock_extract.return_value = ["/tmp/fake.nc"]

    # Task covers a tiny AOI around (0, 0).
    aoi = Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)])
    task = _make_task()
    task.bbox = aoi.bounds  # type: ignore[misc]

    ds = read_satpy(task, reader="abi_l1b", wishlist=["C01"])

    assert isinstance(ds, xr.Dataset)
    assert mock_scene.__setitem__.called
    # Full-disk get_lonlats() must not be called; cropping uses index lookup.
    mock_get_lonlats.assert_not_called()


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_assigns_crs_from_area_definition(
    mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock
) -> None:
    """AreaDefinition CRS is propagated to the returned Dataset for odc-geo."""
    from shapely.geometry import Polygon

    area = AreaDefinition(
        area_id="test",
        description="test",
        proj_id="test",
        projection="epsg:4326",
        width=10,
        height=10,
        area_extent=(-10, -10, 10, 10),
    )

    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["C02"]
    mock_scene.keys.return_value = ["C02"]
    mock_scene.to_xarray_dataset.return_value = xr.Dataset(
        {
            "C02": xr.DataArray(
                np.zeros((10, 10)),
                dims=("y", "x"),
                coords={"y": np.linspace(10, -10, 10), "x": np.linspace(-10, 10, 10)},
                attrs={"area": area},
            )
        }
    )
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = ["/tmp/fake.nc"]
    mock_extract.return_value = ["/tmp/fake.nc"]

    aoi = Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)])
    task = _make_task()
    task.bbox = aoi.bounds  # type: ignore[misc]

    ds = read_satpy(task, reader="abi_l1b", wishlist=["C02"])

    assert isinstance(ds, xr.Dataset)
    assert "C02" in ds.data_vars
    assert ds["C02"].rio.crs is not None
    assert ds["C02"].rio.crs.to_epsg() == 4326


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_call_removes_grid_mapping_from_attrs(
    mock_scene_cls: MagicMock, mock_extract: MagicMock, mock_download: MagicMock
) -> None:
    """Pre-existing grid_mapping attrs are stripped to avoid write conflicts."""
    from shapely.geometry import Polygon

    area = AreaDefinition(
        area_id="test",
        description="test",
        proj_id="test",
        projection="epsg:4326",
        width=10,
        height=10,
        area_extent=(-10, -10, 10, 10),
    )

    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["C02"]
    mock_scene.keys.return_value = ["C02"]
    mock_scene.to_xarray_dataset.return_value = xr.Dataset(
        {
            "C02": xr.DataArray(
                np.zeros((10, 10)),
                dims=("y", "x"),
                coords={"y": np.linspace(10, -10, 10), "x": np.linspace(-10, 10, 10)},
                attrs={"area": area, "grid_mapping": "crs"},
            )
        },
        attrs={"grid_mapping": "crs"},
    )
    mock_scene_cls.return_value = mock_scene

    mock_download.return_value = ["/tmp/fake.nc"]
    mock_extract.return_value = ["/tmp/fake.nc"]

    aoi = Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)])
    task = _make_task()
    task.bbox = aoi.bounds  # type: ignore[misc]

    ds = read_satpy(task, reader="abi_l1b", wishlist=["C02"])

    assert "grid_mapping" not in ds.attrs
    assert "grid_mapping" not in ds["C02"].attrs


def test_read_satpy_entry_point_resolves() -> None:
    registry = AereoRegistry()
    assert registry.has("reader", "read_satpy")
    plugin = registry.get("reader", "read_satpy")
    assert callable(plugin)


def test_crop_indices_bounds_large_full_disk_margin() -> None:
    """A small AOI on a GOES-scale 5424x5424 grid uses crop_margin_px, not 2% of full disk."""
    from aereo.read_satpy.core import _crop_indices_for_area_definition

    # Mimic GOES-16 2 km full-disk dimensions (5424x5424 over +/-54 deg).
    full_disk = AreaDefinition(
        area_id="goes_fd",
        description="GOES-like full disk",
        proj_id="goes_fd",
        projection="epsg:4326",
        width=5424,
        height=5424,
        area_extent=(-129.0, -54.0, -21.0, 54.0),
    )
    # ~5 km (0.05 deg) tile inside the disk (~3 pixels wide).
    small_bounds = (-51.63, -30.08, -51.57, -30.03)
    res_default = _crop_indices_for_area_definition(full_disk, small_bounds)
    res_tight = _crop_indices_for_area_definition(full_disk, small_bounds, crop_margin_px=2)

    assert res_default is not None
    assert res_tight is not None
    r_def, c_def = res_default
    r_tight, c_tight = res_tight
    # Default margin=10 yields ~23x24 px instead of the old 2% (221x227 px).
    assert (r_def.stop - r_def.start) <= 30
    assert (c_def.stop - c_def.start) <= 30
    assert (r_tight.stop - r_tight.start) < (r_def.stop - r_def.start)
    assert (c_tight.stop - c_tight.start) < (c_def.stop - c_def.start)

    with pytest.raises(ValueError, match="crop_margin_px"):
        _crop_indices_for_area_definition(full_disk, small_bounds, crop_margin_px=-1)


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_cleanup_downloads_removes_nc_and_lock_files(
    mock_scene_cls: MagicMock,
    mock_extract: MagicMock,
    mock_download: MagicMock,
    tmp_path: Path,
) -> None:
    """cleanup_downloads=True computes the cropped Dataset and deletes raw downloads + locks."""
    nc_file = tmp_path / "OR_ABI-L2-RRQPEF.nc"
    lock_file = nc_file.with_suffix(".lock")
    nc_file.write_bytes(b"fake-netcdf-payload")
    lock_file.write_text("", encoding="utf-8")

    mock_scene = MagicMock()
    mock_scene.available_dataset_names.return_value = ["RRQPE"]
    mock_scene.keys.return_value = []
    mock_scene.to_xarray_dataset.return_value = xr.Dataset(
        {"RRQPE": xr.DataArray(np.ones((4, 4), dtype=np.float32), dims=("y", "x"))}
    )
    mock_scene_cls.return_value = mock_scene
    mock_download.return_value = [str(nc_file)]
    mock_extract.return_value = [str(nc_file)]

    task = _make_task()
    cast(Any, task).bbox = None

    # Default cleanup_downloads=False keeps files on disk.
    read_satpy(task, reader="abi_l2_nc", wishlist=["RRQPE"], cleanup_downloads=False)
    assert nc_file.exists()
    assert lock_file.exists()

    # cleanup_downloads=True removes downloaded file and sibling .lock after computing.
    ds = read_satpy(task, reader="abi_l2_nc", wishlist=["RRQPE"], cleanup_downloads=True)
    assert float(ds["RRQPE"].mean()) == pytest.approx(1.0)
    assert not nc_file.exists()
    assert not lock_file.exists()

    # cleanup_downloads=True also removes files on exception (finally block).
    nc_file.write_bytes(b"fake-netcdf-payload")
    mock_scene_cls.side_effect = ValueError("boom")
    with pytest.raises(ValueError, match="boom"):
        read_satpy(task, reader="abi_l2_nc", wishlist=["RRQPE"], cleanup_downloads=True)
    assert not nc_file.exists()


@patch("aereo.read_satpy.core.download_task_assets")
@patch("aereo.read_satpy.core.extract_archives")
@patch("aereo.read_satpy.core.Scene")
def test_extra_nc_vars_loads_cropped_bitpacked_dqf_and_propagates_crs(
    mock_scene_cls: MagicMock,
    mock_extract: MagicMock,
    mock_download: MagicMock,
    tmp_path: Path,
) -> None:
    """extra_nc_vars reads raw bit-packed DQF aligned to the cropped AreaDefinition + CRS."""
    import netCDF4

    nc_path = tmp_path / "goes_rrqpef_sample.nc"
    full_dqf = np.zeros((40, 40), dtype=np.uint8)
    full_dqf[18:22, 18:22] = 3  # Bit 0 + Bit 1
    full_dqf[0, 0] = 255  # Fill value outside crop
    with netCDF4.Dataset(str(nc_path), "w") as nc:
        nc.createDimension("y", 40)
        nc.createDimension("x", 40)
        dqf_var = nc.createVariable("DQF", "u1", ("y", "x"), fill_value=255)
        dqf_var.long_name = "ABI L2+ Rainfall Rate (QPE) data quality flags"
        dqf_var[:] = full_dqf

    area = AreaDefinition(
        area_id="test_fd",
        description="test",
        proj_id="test",
        projection="epsg:4326",
        width=40,
        height=40,
        area_extent=(-20.0, -20.0, 20.0, 20.0),
    )

    class _FakeScene(dict[str, Any]):
        def load(self, *args: Any, **kwargs: Any) -> None:
            return None

        def available_dataset_names(self) -> list[str]:
            return ["RRQPE"]

        def to_xarray_dataset(self, datasets: Any = None) -> xr.Dataset:
            da = self["RRQPE"]
            return xr.Dataset({"RRQPE": da})

    y_coords = np.linspace(19.5, -19.5, 40)
    x_coords = np.linspace(-19.5, 19.5, 40)
    rrqpe_da = xr.DataArray(
        np.zeros((40, 40), dtype=np.float32),
        dims=("y", "x"),
        coords={"y": y_coords, "x": x_coords},
        attrs={"area": area},
    )
    fake_scn = _FakeScene({"RRQPE": rrqpe_da})
    mock_scene_cls.return_value = fake_scn
    mock_download.return_value = [str(nc_path)]
    mock_extract.return_value = [str(nc_path)]

    task = _make_task()
    cast(Any, task).bbox = (-2.0, -2.0, 2.0, 2.0)

    ds = read_satpy(
        task,
        reader="abi_l2_nc",
        wishlist=["RRQPE"],
        crop_margin_px=2,
        extra_nc_vars=["DQF"],
        cleanup_downloads=True,
    )

    assert "DQF" in ds.data_vars
    assert ds["DQF"].dtype == np.uint8
    assert ds["DQF"].shape == ds["RRQPE"].shape
    assert ds["DQF"].shape[0] < 40
    assert int(np.count_nonzero(ds["DQF"].values == 3)) == 16
    assert ds["DQF"].rio.crs is not None
    assert ds["DQF"].rio.crs.to_epsg() == 4326
    assert not nc_path.exists()

    # Missing variable raises a clear ValueError.
    nc_path.write_bytes(b"")  # placeholder recreated properly below
    with netCDF4.Dataset(str(nc_path), "w") as nc:
        nc.createDimension("y", 40)
        nc.createDimension("x", 40)
        nc.createVariable("OTHER", "u1", ("y", "x"))[:] = 0
    fake_scn["RRQPE"] = rrqpe_da
    with pytest.raises(ValueError, match="NO_SUCH_VAR"):
        read_satpy(task, reader="abi_l2_nc", wishlist=["RRQPE"], extra_nc_vars=["NO_SUCH_VAR"])
