import gc
import hashlib
import warnings
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence, cast, override

import attrs
import numpy as np
import rioxarray  # noqa: F401
import shapely.ops
import xarray as xr
from aer.asset_downloader import cleanup_asset_safely, download_asset_safely
from aer.eoids import build_eoids_path
from aer.interfaces import ExtractionTask, Extractor
from aer.schemas import ArtifactSchema
from odc.geo.geobox import GeoBox
from pandera.typing.geopandas import GeoDataFrame
from pyresample.area_config import load_area_from_string
from pyresample.geometry import SwathDefinition
from satpy.scene import Scene
from structlog import get_logger

from .utils import (
    create_extraction_artifact,
    create_metadata_from_row,
)


def _geobox_to_pyresample_yaml(geobox: GeoBox, area_id: str) -> str:
    """Construct a pyresample-compatible YAML string from an odc-geo GeoBox."""
    crs = geobox.crs
    if crs is None:
        raise ValueError(f"Cannot convert GeoBox to pyresample YAML: GeoBox has no CRS")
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


logger = get_logger()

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
    """
    if not variables:
        return

    sample_ds = scn[variables[0]]
    area = sample_ds.attrs.get("area")
    if not isinstance(area, SwathDefinition):
        return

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
        return

    union = shapely.ops.unary_union(extents)
    bounds = union.bounds  # (min_lon, min_lat, max_lon, max_lat)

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


class SatpyExtractor(Extractor):
    """Generic extractor plugin using Satpy."""

    supported_collections: Sequence[str] = []

    def extract(
        self,
        extraction_task: ExtractionTask,
        extract_params: Mapping[str, Any] | None = None,
    ) -> GeoDataFrame[ArtifactSchema]:
        """Extract using satpy Scene.resample() with pyresample AreaDefinitions.

        Memory management: the Scene, resampled scenes, and DataArrays are
        explicitly deleted after use.  ``gc.collect()`` is called at key
        points to ensure dask graphs and xarray circular references are
        reclaimed promptly — this is critical when ``max_batch_workers > 1``
        because each worker process runs many tasks sequentially.

        Swath-based scenes (e.g. VIIRS, MODIS, Sentinel-3 OLCI/SLSTR) are
        automatically pre-cropped to the bounding box of the task's grid-cell
        union before the per-cell ``resample()`` loop. This avoids redundant
        full-swath projection for every cell. Gridded scenes (e.g. GOES ABI)
        are unaffected. Pre-crop is skipped when the cell union spans the
        antimeridian or does not overlap the swath.

        Args:
            extraction_task: The task containing assets and grid cells to extract.
            extract_params: Meta-level or tool-level parameters (e.g.
                ``downloader``, ``s3_client``, ``http_session``, ``cache_dir``).
                Domain-specific configuration such as ``padding``,
                ``resampling``, ``calibration``, ``reader``, and ``satellite``
                should be defined on ``extraction_task.profile``.

        Returns:
            GeoDataFrame containing references to extracted artifacts.
        """
        import geopandas as gpd

        extract_params = dict(extract_params or {})

        # Domain-specific config (padding, calibration, reader, …) should live
        # on the profile; extract_params is reserved for meta/tool-level
        # parameters (credentials, downloader, etc.).  Merging of
        # profile.extract_params over batch extract_params happens upstream
        # in Extractor.extract_batches().
        params = dict(extract_params)

        conform_to_shape = extraction_task.profile.conform_to
        target_grid_margin = extraction_task.grid_config.target_grid_margin
        padding = extraction_task.profile.padding or 0

        # Gather all collections present in the task
        all_collections = list(extraction_task.assets["collection"].unique())
        # Use '+' as separator (not ',') because this string flows into EOIDS
        # filenames via the prod-<value> field, and commas in paths break
        # rasterio's format detection.
        joined_collection = "+".join(sorted(all_collections))

        # Determine target variables from profile for all collections
        variables = []
        if extraction_task.profile.collections:
            for collection in all_collections:
                variables.extend(list(extraction_task.profile.collections.get(collection, [])))
            # Deduplicate while preserving order
            variables = list(dict.fromkeys(variables))

        if not variables:
            dataset_name = params.get("dataset_name")
            if dataset_name:
                variables = [dataset_name]

        if not variables:
            raise ValueError(f"No variables found in profile or params for collections {joined_collection}")

        # Extract s3_client if user passed it (for authenticated S3 downloads from Earthdata)
        # Note: S3 direct access only works when running in AWS us-west-2 region
        s3_client = params.get("s3_client")

        # Extract http_session for HTTPS downloads (works from anywhere)
        # Use earthaccess.get_requests_https_session() to create
        http_session = params.get("http_session")

        # Resolve downloader with per-profile precedence
        downloader = extraction_task.profile.downloader or extract_params.get("downloader")

        # Download every file in the task
        all_local_paths = []
        for _, row in extraction_task.assets.iterrows():
            meta_row = create_metadata_from_row(row, params, extraction_task, collection=joined_collection)
            # When a custom downloader is provided, prefer HTTPS URLs over S3
            # so that the downloader receives a scheme it can handle.
            href = meta_row.href
            if downloader is not None:
                https_url = row.get("https_url")
                if https_url:
                    href = https_url
            download_asset_safely(
                href=href,
                local_path=meta_row.local_path,
                s3_client=s3_client,
                http_session=http_session,
                downloader=downloader,
            )
            all_local_paths.append(meta_row.local_path)
            logger.debug(
                "file_downloaded",
                local_path=str(meta_row.local_path),
                engine="pyresample",
            )

        # Expand any zip archives (e.g. Sentinel-3 .SEN3 products) to their
        # constituent netCDF files so Satpy can read them directly.
        nc_paths: list[str] = []
        for p in all_local_paths:
            path = Path(p)
            if path.suffix == ".zip":
                extract_dir = path.parent / path.stem
                if not extract_dir.exists():
                    with zipfile.ZipFile(path, "r") as zf:
                        zf.extractall(extract_dir)
                sen3_dirs = [d for d in extract_dir.iterdir() if d.is_dir() and d.suffix == ".SEN3"]
                if sen3_dirs:
                    nc_files = list(sen3_dirs[0].glob("*.nc"))
                    nc_paths.extend(str(f) for f in nc_files)
                else:
                    nc_paths.append(str(p))
            else:
                nc_paths.append(str(p))

        # Get reader from params
        reader = params.get("reader")

        # Initialize metadata using the first row for shared task-level values
        first_row = extraction_task.assets.iloc[0]
        meta_init = create_metadata_from_row(
            first_row,
            params,
            extraction_task,
            dataset_name=variables[0],
            collection=joined_collection,
        )

        grid_cells = self._get_grid_cells(extraction_task)

        artifact_rows = []

        print("MARGIN:", target_grid_margin)
        resampling: str = params.get("resampling", "nearest")
        cache_dir: str | None = params.get("cache_dir", None)

        # --- Main extraction loop ---
        # We wrap Scene creation in try/finally to guarantee cleanup even on
        # errors, which is especially important for worker processes that
        # handle multiple tasks sequentially.
        scn: Scene | None = None
        try:
            if reader:
                scn = Scene(filenames=nc_paths, reader=reader)
            else:
                scn = Scene(filenames=nc_paths)

            available_datasets = scn.available_dataset_names()

            for var in variables:
                if var not in available_datasets:
                    raise ValueError(
                        f"Requested dataset {var} not available in {nc_paths}. Available datasets: {available_datasets}"
                    )

            scn.load(variables, calibration=meta_init.calibration)

            _crop_swath_to_cells(scn, variables, extraction_task, meta_init)

            conform_to_shape = extraction_task.profile.conform_to
            for gc_ in grid_cells:
                # Metadata for this grid cell (shared across all variables)
                meta = create_metadata_from_row(
                    first_row,
                    params,
                    extraction_task,
                    dataset_name=variables[0],
                    collection=joined_collection,
                )

                area_def_obj = gc_.area_def(
                    meta.resolution,
                    padding=padding,
                    margin=target_grid_margin,
                    conform_to=conform_to_shape,
                )
                utm_crs = gc_.utm_crs

                rsampled_scn = None
                cell_das: list[Any] = []
                try:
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
                            resampler=resampling,
                            **({"cache_dir": cache_dir} if cache_dir else {}),
                        )

                    for var in variables:
                        cell_da = rsampled_scn[var]
                        cell_da = cell_da.rio.write_crs(utm_crs)
                        cell_das.append(cell_da)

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
                        f"{meta.granule_id}_{area_name}_{'+'.join(variables)}".encode()
                    ).hexdigest()

                    if output_path.exists():
                        artifact = create_extraction_artifact(artifact_id, meta, output_path, gc_)
                        artifact_rows.append(attrs.asdict(artifact))
                        continue

                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    stacked = xr.concat(cell_das, dim="band")
                    stacked.rio.to_raster(
                        str(output_path),
                        driver="GTiff",
                        compress="deflate",
                        predictor=3,
                        zlevel=1,
                    )

                    artifact = create_extraction_artifact(artifact_id, meta, output_path, gc_)
                    artifact_rows.append(attrs.asdict(artifact))
                finally:
                    # Free the resampled scene and DataArrays immediately.
                    # These hold large numpy/dask arrays that must not
                    # accumulate across grid-cell iterations.
                    del cell_das, rsampled_scn

            # After processing all grid cells, nudge the garbage collector
            # to reclaim dask graphs and xarray internals that may hold
            # circular references.
            gc.collect()

        finally:
            # Unconditionally release the Scene and all its loaded datasets.
            if scn is not None:
                scn.unload()
                del scn
            gc.collect()

        if not artifact_rows:
            raise ValueError(f"All grid cells failed for granule: {meta_init.granule_id}")

        for local_path in all_local_paths:
            cleanup_asset_safely(
                local_path=local_path,
                chunk_id=extraction_task.task_context.get("chunk_id"),
                total_chunks=extraction_task.task_context.get("total_chunks", 1),
            )

        gdf = gpd.GeoDataFrame(artifact_rows, geometry="geometry")
        return cast(GeoDataFrame[ArtifactSchema], ArtifactSchema.validate(gdf))

    @staticmethod
    def _get_grid_cells(extraction_task: ExtractionTask) -> Sequence[Any]:
        """Return the grid cells for a task.

        Prefer ``extraction_task.grid_cells`` (set by :meth:`prepare_for_extraction`)
        so that engines use the exact, pre-computed subset of cells.
        """
        if hasattr(extraction_task, "grid_cells") and extraction_task.grid_cells:
            return extraction_task.grid_cells
        return extraction_task.task_context.get("grid_cells", [])
