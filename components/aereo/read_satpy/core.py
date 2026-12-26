from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from aereo.asset_downloader import DownloaderCallable, download_task_assets, extract_archives
from aereo.interfaces import ExtractionTask, infer_dataset_time_bounds
from pydantic import ConfigDict, validate_call
from pyresample.geometry import AreaDefinition, SwathDefinition
from satpy.scene import Scene
from structlog import get_logger

logger = get_logger()

DEFAULT_CROP_MARGIN_PX: int = 10
_SKIPPED_NC_ATTRS: frozenset[str] = frozenset({"grid_mapping", "scale_factor", "add_offset", "coordinates"})


def _crop_indices_for_area_definition(
    area: AreaDefinition,
    bounds: tuple[float, float, float, float],
    *,
    crop_margin_px: int = DEFAULT_CROP_MARGIN_PX,
) -> tuple[slice, slice] | None:
    """Return row/column slices that cover *bounds* inside *area*.

    Unlike the SwathDefinition path, this avoids calling
    ``area.get_lonlats()`` on the full grid, which can allocate many
    gigabytes for high-resolution geostationary full-disk scenes.
    Instead, it samples the WGS84 bounding box and converts lon/lat
    points to array indices using the area's projection.

    Args:
        area: The gridded area definition to crop.
        bounds: ``(min_lon, min_lat, max_lon, max_lat)`` of the patch
            union.
        crop_margin_px: Non-negative padding in pixels added on each side of
            the projected AOI bounds. Defaults to ``10``.

    Returns:
        A ``(row_slice, col_slice)`` tuple, or ``None`` if none of the
        sampled points project into the area.

    Raises:
        ValueError: If *crop_margin_px* is negative.
    """
    if crop_margin_px < 0:
        raise ValueError(f"crop_margin_px must be >= 0, got {crop_margin_px}")

    min_lon, min_lat, max_lon, max_lat = bounds

    # Sample the bounding box with a small grid.  This handles patches
    # whose corners fall outside the visible disk (e.g. geostationary
    # edges) as long as some interior points are visible.
    lons = np.linspace(min_lon, max_lon, 5)
    lats = np.linspace(min_lat, max_lat, 5)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # get_array_indices_from_lonlat returns (cols, rows).
    cols, rows = area.get_array_indices_from_lonlat(lon_grid.ravel(), lat_grid.ravel())

    valid_cols = np.ma.compressed(cols)
    valid_rows = np.ma.compressed(rows)

    if valid_cols.size == 0 or valid_rows.size == 0:
        return None

    margin = int(crop_margin_px)

    c0 = max(0, int(valid_cols.min()) - margin)
    c1 = min(area.shape[1] - 1, int(valid_cols.max()) + margin)
    r0 = max(0, int(valid_rows.min()) - margin)
    r1 = min(area.shape[0] - 1, int(valid_rows.max()) + margin)

    return slice(r0, r1 + 1), slice(c0, c1 + 1)


def _crop_to_cells(
    scn: Scene,
    task: ExtractionTask,
    *,
    crop_margin_px: int = DEFAULT_CROP_MARGIN_PX,
) -> tuple[slice, slice, tuple[int, int]] | None:
    """Crop all loaded datasets to the task's AOI bounding box.

    Applies to both ``SwathDefinition`` and ``AreaDefinition``
    geometries.  The crop is performed once per task, before
    converting to an ``xr.Dataset``.

    Returns:
        ``(row_slice, col_slice, original_shape)`` when cropping was applied,
        or ``None`` when skipped. The scene is modified in-place.
    """
    bounds = task.bbox
    if bounds is None:
        return None

    # Use only datasets that Satpy actually loaded, not every dataset
    # known to the reader. available_dataset_names() returns the latter
    # and may include bands (e.g. I01) that were not requested.
    variables = list(scn.keys())
    if not variables:
        return None

    sample_ds = scn[variables[0]]
    area = sample_ds.attrs.get("area")
    if not isinstance(area, (SwathDefinition, AreaDefinition)):
        return None

    if bounds[0] > bounds[2]:
        logger.warning("crop_antimeridian_skip", bounds=bounds)
        return None

    # Build the cropped area definition.
    if isinstance(area, SwathDefinition):
        lats = area.lats
        lons = area.lons
        row_mask = (lats >= bounds[1]) & (lats <= bounds[3])
        col_mask = (lons >= bounds[0]) & (lons <= bounds[2])

        rows = np.where(np.asarray(row_mask.any(axis=1)))[0]
        cols = np.where(np.asarray(col_mask.any(axis=0)))[0]

        if rows.size == 0 or cols.size == 0:
            logger.warning("crop_no_overlap", bounds=bounds)
            return None

        row_slice = slice(int(rows[0]), int(rows[-1]) + 1)
        col_slice = slice(int(cols[0]), int(cols[-1]) + 1)

        cropped_lons = lons[row_slice, col_slice]
        cropped_lats = lats[row_slice, col_slice]
        cropped_area: SwathDefinition | AreaDefinition = SwathDefinition(lons=cropped_lons, lats=cropped_lats)
    else:
        crop_result = _crop_indices_for_area_definition(area, bounds, crop_margin_px=crop_margin_px)
        if crop_result is None:
            logger.warning("crop_no_overlap", bounds=bounds)
            return None
        row_slice, col_slice = crop_result
        cropped_area = area[row_slice, col_slice]

    orig_shape = (int(area.shape[0]), int(area.shape[1]))

    # Iterate over loaded datasets only. Scene does not have .items(),
    # so we index by each loaded key to guarantee keys and values match.
    for ds_id in variables:
        ds = cast(xr.DataArray, scn[ds_id])
        if ds.shape[-2:] != area.shape:
            continue
        # Use ellipsis so the slice targets the trailing (y, x)
        # dimensions regardless of whether the array is 2-D or has
        # leading dims.
        cropped_ds = ds[..., row_slice, col_slice]
        cropped_ds.attrs["area"] = cropped_area
        scn[ds_id] = cropped_ds

    return row_slice, col_slice, orig_shape


def _cleanup_downloaded_paths(local_paths: Sequence[str]) -> None:
    """Remove downloaded asset files, lock files, and extracted zip directories."""
    for raw_path in local_paths:
        path = Path(raw_path)
        for target in (path, path.with_suffix(".lock")):
            try:
                target.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("cleanup_unlink_failed", path=str(target), error=str(exc))
        if path.suffix == ".zip":
            extract_dir = path.parent / path.stem
            try:
                if extract_dir.is_dir():
                    shutil.rmtree(extract_dir, ignore_errors=True)
            except OSError as exc:
                logger.debug("cleanup_rmtree_failed", path=str(extract_dir), error=str(exc))
            try:
                extract_dir.with_suffix(".lock").unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("cleanup_lock_unlink_failed", path=str(extract_dir.with_suffix(".lock")), error=str(exc))


def _load_extra_nc_vars(
    scene_paths: Sequence[str],
    extra_nc_vars: Sequence[str],
    ds: xr.Dataset,
    crop_info: tuple[slice, slice, tuple[int, int]] | None,
) -> xr.Dataset:
    """Load auxiliary raw NetCDF variables (e.g. bit-packed ``DQF``) onto *ds*.

    Variables are read with ``set_auto_maskandscale(False)`` so raw bit-packed
    integer quality flags are preserved without silent float/NaN coercion, and
    sliced directly on disk using the same ``(row_slice, col_slice)`` computed
    for the Satpy scene.
    """
    import netCDF4

    needed = [v for v in extra_nc_vars if v not in ds.data_vars]
    if not needed:
        return ds

    # Pick a reference spatial DataArray (if any) to share trailing coords & AreaDefinition.
    ref_da: xr.DataArray | None = None
    for candidate in ds.data_vars.values():
        if candidate.ndim >= 2:
            ref_da = candidate
            break

    loaded: dict[str, xr.DataArray] = {}
    remaining = list(needed)

    for raw_path in scene_paths:
        if not remaining:
            break
        path = Path(raw_path)
        if not path.is_file():
            continue
        try:
            nc = netCDF4.Dataset(str(path), mode="r")
        except OSError:
            continue
        try:
            for var_name in list(remaining):
                if var_name not in nc.variables:
                    continue
                nc_var = nc.variables[var_name]
                nc_var.set_auto_maskandscale(False)
                if nc_var.ndim < 2:
                    raise ValueError(
                        f"extra_nc_vars entry {var_name!r} in {raw_path!r} must be at least 2-D, got shape {nc_var.shape}"
                    )
                if crop_info is not None:
                    row_slice, col_slice, orig_shape = crop_info
                    if tuple(int(d) for d in nc_var.shape[-2:]) != orig_shape:
                        raise ValueError(
                            f"extra_nc_vars entry {var_name!r} spatial shape {nc_var.shape[-2:]} "
                            f"does not match cropped scene shape {orig_shape}"
                        )
                    raw_arr = np.asarray(nc_var[..., row_slice, col_slice])
                else:
                    raw_arr = np.asarray(nc_var[...])

                trailing_dims: tuple[str, str]
                coords: dict[str, Any] = {}
                attrs: dict[str, Any] = {}
                for attr_name in nc_var.ncattrs():
                    if attr_name not in _SKIPPED_NC_ATTRS:
                        attrs[attr_name] = nc_var.getncattr(attr_name)

                if ref_da is not None and ref_da.shape[-2:] == raw_arr.shape[-2:]:
                    y_dim, x_dim = str(ref_da.dims[-2]), str(ref_da.dims[-1])
                    trailing_dims = (y_dim, x_dim)
                    if y_dim in ref_da.coords:
                        coords[y_dim] = ref_da.coords[y_dim]
                    if x_dim in ref_da.coords:
                        coords[x_dim] = ref_da.coords[x_dim]
                    if "area" in ref_da.attrs:
                        attrs["area"] = ref_da.attrs["area"]
                else:
                    trailing_dims = ("y", "x")

                leading_dims = tuple(f"{var_name}_dim_{i}" for i in range(raw_arr.ndim - 2))
                loaded[var_name] = xr.DataArray(
                    raw_arr,
                    dims=(*leading_dims, *trailing_dims),
                    coords=coords,
                    attrs=attrs,
                )
                remaining.remove(var_name)
        finally:
            nc.close()

    if remaining:
        raise ValueError(f"Requested extra_nc_vars {remaining!r} were not found in scene files {list(scene_paths)!r}")

    return ds.assign(loaded)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def read_satpy(
    task: ExtractionTask,
    reader: str | None = None,
    reader_kwargs: dict[str, Any] | None = None,
    wishlist: list[str] | None = None,
    calibration: str = "*",
    resolution: str = "*",
    polarization: str = "*",
    level: str = "*",
    modifiers: str = "*",
    generate: bool = True,
    unload: bool = True,
    downloader: DownloaderCallable | None = None,
    download_workers: int = 1,
    output_datasets: list[str] | None = None,
    crop_margin_px: int = DEFAULT_CROP_MARGIN_PX,
    cleanup_downloads: bool = False,
    extra_nc_vars: list[str] | None = None,
) -> xr.Dataset:
    """Read data for the given task using Satpy.

    Args:
        task: The extraction task containing assets to read.
        reader: Satpy reader to use (e.g. ``"olci_l1b"``).
        reader_kwargs: Keyword arguments to pass to the reader.
        wishlist: List of dataset names to load from the scene.
        calibration: Calibration mode to use.
        resolution: Resolution to use.
        polarization: Polarization to use.
        level: Level to use.
        modifiers: Modifiers to use.
        generate: Whether to generate the datasets.
        unload: Whether to unload the datasets after loading.
        downloader: Optional custom downloader callable.
        download_workers: Max threads for concurrent asset downloads.
        output_datasets: List of dataset names to return.
        crop_margin_px: Non-negative pixel padding around the projected AOI
            bounds when cropping ``AreaDefinition`` grids (default ``10``).
        cleanup_downloads: When ``True``, materialize the cropped dataset into
            memory and delete downloaded asset files, lock files, and extracted
            archive directories before returning. Defaults to ``False``.
        extra_nc_vars: Optional list of raw NetCDF variable names (e.g.
            ``["DQF"]`` for GOES-R ``abi_l2_nc``) to read directly with
            ``set_auto_maskandscale(False)``, cropped to the same spatial
            slice and attached to the returned dataset.

    Returns:
        ``xr.Dataset`` containing the loaded data variables with
        inferred temporal bounds.

    Raises:
        ValueError: If a requested variable is not available in the
            downloaded assets, or if *crop_margin_px* is negative.
        RuntimeError: If a Satpy reader dependency is missing.
    """
    if crop_margin_px < 0:
        raise ValueError(f"crop_margin_px must be >= 0, got {crop_margin_px}")

    local_paths = download_task_assets(
        task,
        downloader=downloader,
        download_workers=download_workers,
    )
    try:
        scene_paths = extract_archives(local_paths)

        try:
            scn = Scene(filenames=scene_paths, reader=reader, reader_kwargs=reader_kwargs)
        except ValueError as exc:
            msg = str(exc)
            if "No supported files found" in msg and "cannot find module" in msg:
                # Satpy raises this when a reader dependency (e.g. netCDF4,
                # pyhdf, h5netcdf) is missing.  Parse the missing module from
                # the nested error message so the user gets a clear hint.
                import re

                match = re.search(r"No module named ['\"]([^'\"]+)['\"]", msg)
                missing = match.group(1) if match else "a required dependency"
                raise RuntimeError(
                    f"Satpy reader '{reader}' requires {missing} which is not "
                    f"installed.  Install it (e.g. 'pip install {missing}') and try again."
                ) from exc
            raise

        scn.load(
            wishlist,
            calibration=calibration,
            resolution=resolution,
            polarization=polarization,
            level=level,
            modifiers=modifiers,
            generate=generate,
        )

        if not scn.available_dataset_names():
            raise ValueError(
                f"Satpy loaded zero datasets from {scene_paths} with reader "
                f"'{reader}'.  Check that the files match the reader and that "
                f"the requested calibration ('{calibration}') / wishlist "
                f"({wishlist}) are supported by this data product."
            )

        # Crop data to the task's AOI bounds before converting to
        # dataset.  This avoids loading or resampling the entire scene
        # when only a small patch is needed.
        crop_info = _crop_to_cells(scn, task, crop_margin_px=crop_margin_px)

        ds = scn.to_xarray_dataset(datasets=output_datasets)

        if extra_nc_vars:
            ds = _load_extra_nc_vars(scene_paths, extra_nc_vars, ds, crop_info)

        # Propagate the Satpy AreaDefinition CRS to each gridded DataArray so
        # that odc-geo reprojection (e.g. for GOES ABI L1B) recognises the
        # dataset as georegistered. Use rioxarray to write the CRS because it
        # stores CRS metadata in a way that is compatible with both odc-geo
        # and rioxarray.to_raster. Remove any pre-existing 'grid_mapping'
        # attribute to avoid the conflict raised when xarray later tries to
        # encode the CRS. SwathDefinition data are left untouched; those are
        # handled by reproject_swath.
        if "grid_mapping" in ds.attrs:
            del ds.attrs["grid_mapping"]

        for name, da in ds.data_vars.items():
            area = da.attrs.get("area")
            if isinstance(area, AreaDefinition):
                if "grid_mapping" in da.attrs:
                    da = da.copy()
                    del da.attrs["grid_mapping"]
                ds[name] = da.rio.write_crs(area.crs)

        ds = infer_dataset_time_bounds(ds)

        if cleanup_downloads:
            # Materialize lazy dask-backed arrays from the cropped AOI before
            # removing the underlying downloaded files on disk.
            ds = ds.compute()

        return ds
    finally:
        if cleanup_downloads:
            _cleanup_downloaded_paths(local_paths)
