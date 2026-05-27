from __future__ import annotations

import gc
import hashlib
import warnings
from pathlib import Path
from typing import Any, Sequence

import dask
import numpy as np
import rioxarray  # noqa: F401
import shapely.ops
import xarray as xr
from aereo.eoids import build_eoids_path
from aereo.interfaces import ExtractionTask
from odc.geo.geobox import GeoBox
from pyresample.area_config import load_area_from_string
from pyresample.geometry import SwathDefinition
from satpy.scene import Scene
from structlog import get_logger

from .config import (
    SatpyConfig,
    _first_variable,
    build_meta_params,
    create_extraction_artifact,
    create_metadata_from_row,
)

logger = get_logger()


def _resolve_predictor(config: SatpyConfig, dtype: np.dtype) -> int:
    """Return the GDAL TIFF predictor to use.

    * If the user supplied an explicit ``predictor`` in the task params,
      that value is returned unchanged.
    * For floating-point dtypes predictor **3** (floating-point differencing)
      gives the best compression ratio with ``DEFLATE``.
    * For integer, boolean, or mask dtypes predictor **3** is invalid and
      will raise at write time, so we fall back to **1** (no prediction).
      The user can still force predictor **2** (horizontal differencing) via
      params when they know it is appropriate for their data.
    """
    if config.predictor is not None:
        return config.predictor
    if np.issubdtype(dtype, np.floating):
        return 3
    return 1


# Suppress RuntimeWarnings emitted by dask worker threads when computing
# trigonometric projections over NaN/space pixels (e.g. sin/cos on invalid
# values at the edges of the satellite disk). These are benign and expected —
# they result from out-of-Earth-disk pixels in geostationary imagery.
# `catch_warnings()` context managers cannot suppress these because dask
# workers run in separate threads that don't inherit thread-local warning filters.
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="invalid value encountered in.*",
)
# Suppress noisy xarray chunk-alignment warnings emitted by satpy's NetCDF
# reader (e.g. "The specified chunks separate the stored chunks along
# dimension ...").  These are benign — satpy uses its own chunking strategy
# and rechunks internally — but they flood the console during VIIRS reads.
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="The specified chunks separate the stored chunks along dimension.*",
)
# Suppress xarray "Duplicate dimension names" warnings triggered by
# Sentinel-3 OLCI instrument_data.nc files that contain variables with
# dims=('bands', 'bands').  The data loads correctly despite the warning.
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Duplicate dimension names present.*",
)

# Suppress satpy's "Can't load ancillary dataset" log messages.
# These fire when OLCI radiance files reference *_unc.nc uncertainty
# datasets via the CF ``ancillary_variables`` attribute, but the unc
# files are intentionally excluded.  The warning is emitted through
# Python ``logging``, not ``warnings``, so a log filter is required.
import logging as _logging  # noqa: E402


class _AncillaryFilter(_logging.Filter):
    """Drop 'Can't load ancillary dataset' records from satpy reader."""

    def filter(self, record: _logging.LogRecord) -> bool:  # noqa: A003
        return "Can't load ancillary dataset" not in record.getMessage()


_logging.getLogger("satpy.readers.core.yaml_reader").addFilter(_AncillaryFilter())


def _geobox_to_pyresample_yaml(geobox: GeoBox, area_id: str) -> str:
    """Construct a pyresample-compatible YAML string from an odc-geo GeoBox.

    Args:
        geobox: The odc-geo GeoBox defining the target area.
        area_id: Identifier string for the area definition.

    Returns:
        YAML snippet accepted by :func:`pyresample.area_config.load_area_from_string`.

    Raises:
        ValueError: If the GeoBox has no CRS or no EPSG code.
    """
    crs = geobox.crs
    if crs is None:
        raise ValueError("Cannot convert GeoBox to pyresample YAML: GeoBox has no CRS")
    epsg_code = crs.to_epsg()
    if epsg_code is None:
        raise ValueError(f"Cannot convert GeoBox to pyresample YAML: CRS {geobox.crs} has no EPSG code")
    ll = geobox.extent.boundingbox
    return (
        f"{area_id}:\n"
        f"  description: Area defined for {area_id} in EPSG:{epsg_code}\n"
        f"  projection:\n"
        f"    EPSG: {epsg_code}\n"
        f"  shape:\n"
        f"    height: {geobox.shape.y}\n"
        f"    width: {geobox.shape.x}\n"
        f"  area_extent:\n"
        f"    lower_left_xy: [{ll.left}, {ll.bottom}]\n"
        f"    upper_right_xy: [{ll.right}, {ll.top}]\n"
        f"    units: m\n"
    )


def _compute_cell_bounds(
    extraction_task: ExtractionTask,
    meta: Any,
) -> tuple[float, float, float, float] | None:
    """Return the WGS-84 bounding box of all grid cells, or ``None`` if empty."""
    padding = extraction_task.profile.padding or 0
    target_grid_margin = extraction_task.grid_config.target_grid_margin
    conform_to_shape = extraction_task.profile.conform_to

    extents: list[Any] = []
    for gc_ in extraction_task.grid_cells:
        area_def_obj = gc_.area_def(
            meta.resolution,
            padding=padding,
            margin=target_grid_margin,
            conform_to=conform_to_shape,
        )
        wgs84_extent = area_def_obj.extent.to_crs("EPSG:4326")
        extents.append(wgs84_extent.geom)

    if not extents:
        return None

    union = shapely.ops.unary_union(extents)
    return union.bounds  # (min_lon, min_lat, max_lon, max_lat)


def _crop_swath_to_cells(
    scn: Scene,
    variables: Sequence[str],
    extraction_task: ExtractionTask,
    meta: Any,
) -> None:
    """Crop all loaded datasets to the bounding box of the task's grid cells.

    Only applies when datasets are on a ``SwathDefinition``. Gridded scenes
    (``AreaDefinition``) are left untouched. The crop is performed once per
    task, before the per-cell ``resample()`` loop.

    Args:
        scn: The satpy Scene containing loaded datasets.
        variables: List of loaded variable names to inspect for swath geometry.
        extraction_task: The task defining grid cells and profile settings.
        meta: Granule metadata (used for resolution and padding lookups).
    """
    if not variables:
        return

    sample_ds = scn[variables[0]]
    area = sample_ds.attrs.get("area")
    if not isinstance(area, SwathDefinition):
        return

    bounds = _compute_cell_bounds(extraction_task, meta)
    if bounds is None:
        return

    if bounds[0] > bounds[2]:
        logger.warning("swath_crop_antimeridian_skip", bounds=bounds)
        return

    swath = area
    lats = swath.lats
    lons = swath.lons

    row_mask = (lats >= bounds[1]) & (lats <= bounds[3])
    col_mask = (lons >= bounds[0]) & (lons <= bounds[2])

    rows = np.where(np.asarray(row_mask.any(axis=1)))[0]
    cols = np.where(np.asarray(col_mask.any(axis=0)))[0]

    if rows.size == 0 or cols.size == 0:
        logger.warning("swath_crop_no_overlap", bounds=bounds)
        return

    row_slice = slice(int(rows[0]), int(rows[-1]) + 1)
    col_slice = slice(int(cols[0]), int(cols[-1]) + 1)

    cropped_lons = lons[row_slice, col_slice]
    cropped_lats = lats[row_slice, col_slice]
    cropped_swath = SwathDefinition(lons=cropped_lons, lats=cropped_lats)

    # Iterate over loaded datasets only.  ``available_dataset_names()``
    # returns every dataset the reader knows about, including unloaded
    # geolocation arrays; accessing them raises KeyError.
    for ds_id, ds in zip(scn.keys(), scn.values()):
        if ds.shape[-2:] != lons.shape:
            continue
        # Use ellipsis so the slice targets the trailing (y, x) dimensions
        # regardless of whether the array is 2-D or has leading dims.
        cropped_ds = ds[..., row_slice, col_slice]
        cropped_ds.attrs["area"] = cropped_swath
        scn[ds_id] = cropped_ds


def build_scene(paths: list[str], config: SatpyConfig) -> Scene:
    """Initialise a satpy :class:`Scene`, validate variables, and load datasets.

    Args:
        paths: List of scene-ready file paths.
        config: Resolved Satpy configuration with reader, variables, and calibration.

    Returns:
        A satpy Scene with the requested datasets loaded.

    Raises:
        ValueError: If any requested variable is not available in the provided files.
    """
    if config.reader:
        scn = Scene(filenames=paths, reader=config.reader)
    else:
        scn = Scene(filenames=paths)

    available_datasets = set(scn.available_dataset_names())
    for var in config.variables:
        if var not in available_datasets:
            raise ValueError(
                f"Requested dataset {var} not available in {paths}. Available datasets: {available_datasets}"
            )

    scn.load(config.variables, calibration=config.calibration)
    return scn


def _resample_cell_data(
    scn: Scene,
    gc_: Any,
    meta: Any,
    config: SatpyConfig,
) -> tuple[Any, list[Any]]:
    """Resample *scn* to a single grid cell and extract DataArrays.

    Args:
        scn: The source satpy Scene.
        gc_: Grid-cell object defining the target area.
        meta: Granule metadata (used for resolution and area naming).
        config: Resolved Satpy configuration.

    Returns:
        Tuple of ``(resampled_scene, list_of_cell_dataarrays)``.
    """
    area_def_obj = gc_.area_def(
        meta.resolution,
        padding=config.padding,
        margin=config.margin,
        conform_to=config.conform_to_shape,
    )
    utm_crs = gc_.utm_crs

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="You will likely lose important projection information",
            category=UserWarning,
            module="pyproj",
        )
        area_id = gc_.area_name(meta.resolution)
        area_yaml = _geobox_to_pyresample_yaml(area_def_obj, area_id)
        target_area = load_area_from_string(area_yaml, area_id)

        rsampled_scn = scn.resample(
            target_area,
            unload=True,
            generate=False,
            resampler=config.resampling,
            **({"cache_dir": config.cache_dir} if config.cache_dir else {}),
        )

    cell_das: list[Any] = []
    for var in config.variables:
        cell_da = rsampled_scn[var]
        cell_da = cell_da.rio.write_crs(utm_crs)
        cell_das.append(cell_da)

    return rsampled_scn, cell_das


def _write_cell_raster(
    stacked: Any,
    output_path: Path,
    config: SatpyConfig,
    delayed_writes: list[Any],
) -> None:
    """Write a stacked DataArray to disk, optionally deferring the computation.

    Args:
        stacked: The xarray DataArray to persist.
        output_path: Destination file path.
        config: Resolved Satpy configuration.
        delayed_writes: Mutable list that receives deferred write objects
            when ``config.delay_writes`` is ``True``.
    """
    predictor = _resolve_predictor(config, stacked.dtype)
    raster_kwargs = {
        "driver": "GTiff",
        "compress": "deflate",
        "predictor": predictor,
        "zlevel": config.zlevel,
    }

    if config.delay_writes:
        delayed = stacked.rio.to_raster(
            str(output_path),
            compute=False,
            lock=True,
            **raster_kwargs,
        )
        if delayed is not None:
            delayed_writes.append(delayed)
    else:
        stacked.rio.to_raster(str(output_path), **raster_kwargs)


def process_cells(
    scn: Scene,
    extraction_task: ExtractionTask,
    config: SatpyConfig,
) -> list[Any]:
    """Resample *scn* to each grid cell and write multiband rasters.

    When ``config.delay_writes`` is ``True``, raster writes are deferred
    via ``rioxarray``'s ``compute=False`` + ``lock=True`` and all writes
    are executed in a single ``dask.compute()`` call at the end.  This
    mirrors the pattern used in ``aereo-extract-odc-stac`` and can reduce
    peak memory when the resampled arrays are dask-backed because dask
    can stream chunks to disk rather than materialising every cell in
    memory before any I/O begins.

    Returns a list of :class:`ExtractionArtifact` objects.
    """
    first_row = extraction_task.assets.iloc[0]
    params = build_meta_params(config)
    meta = create_metadata_from_row(
        first_row,
        params,
        extraction_task,
        dataset_name=_first_variable(config),
        collection=config.joined_collection,
    )

    _crop_swath_to_cells(scn, config.variables, extraction_task, meta)

    grid_cells = extraction_task.grid_cells
    if not grid_cells:
        grid_cells = extraction_task.task_context.get("grid_cells", [])

    artifacts: list[Any] = []
    delayed_writes: list[Any] = []
    _variables_hash_key = "+".join(config.variables)

    for gc_ in grid_cells:
        rsampled_scn = None
        cell_das: list[Any] = []
        try:
            rsampled_scn, cell_das = _resample_cell_data(scn, gc_, meta, config)

            output_path = build_eoids_path(
                local_dir=meta.local_dir,
                profile=extraction_task.profile,
                cell_id=gc_.id(),
                start_time=meta.start_time,
                end_time=meta.end_time,
                collection=meta.collection,
                variable=meta.dataset_name,
                resolution=meta.resolution,
            )

            area_name = gc_.area_name(meta.resolution)
            artifact_id = hashlib.md5(
                f"{meta.granule_id}_{area_name}_{_variables_hash_key}".encode()
            ).hexdigest()

            if output_path.exists():
                artifact = create_extraction_artifact(artifact_id, meta, output_path, gc_)
                artifacts.append(artifact)
                continue

            output_path.parent.mkdir(parents=True, exist_ok=True)
            stacked = xr.concat(cell_das, dim="band")
            _write_cell_raster(stacked, output_path, config, delayed_writes)

            artifact = create_extraction_artifact(artifact_id, meta, output_path, gc_)
            artifacts.append(artifact)
        finally:
            # Free the resampled scene and DataArrays immediately.
            # These hold large numpy/dask arrays that must not
            # accumulate across grid-cell iterations.
            del cell_das, rsampled_scn

    # After processing all grid cells, nudge the garbage collector
    # to reclaim dask graphs and xarray internals that may hold
    # circular references.
    gc.collect()

    if delayed_writes:
        logger.info(
            "computing_delayed_writes",
            n_writes=len(delayed_writes),
        )
        dask.compute(*delayed_writes)

    return artifacts
