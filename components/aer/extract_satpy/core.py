import hashlib
import warnings
from typing import Any, Sequence, cast, override
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import attrs
import rioxarray  # noqa: F401
import pandas as pd
import geopandas as gpd

from aer.interfaces import ExtractionTask, Extractor
from aer.schemas import ArtifactSchema, AssetSchema
from collections.abc import Mapping
from pandera.typing.geopandas import GeoDataFrame
from shapely.geometry.base import BaseGeometry
from structlog import get_logger

from .utils import (
    create_extraction_artifact,
    create_metadata_from_row,
    detect_combo,
    parse_goes_filename,
    detect_reader,
    map_channel_ids_to_satpy_names,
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


def _extract_wrapper(args):
    """Top-level wrapper to make the call picklable."""
    _, batch, extract_params = args
    from aer.extract_satpy.core import SatpyExtractor

    instance = SatpyExtractor()
    return instance.extract(batch, extract_params)


class SatpyExtractor(Extractor, plugin_abstract=False):
    """Generic extractor plugin using Satpy."""

    supported_collections: Sequence[str] = []

    def __init__(self, target_grid_d: int = 10_000, target_grid_overlap: bool = False):
        self._target_grid_d = target_grid_d
        self._target_grid_overlap = target_grid_overlap

    @property
    @override
    def target_grid_d(self) -> int:
        return self._target_grid_d

    @property
    @override
    def target_grid_overlap(self) -> bool:
        return self._target_grid_overlap

    def _add_resolution(
        self,
        search_results: GeoDataFrame[AssetSchema],
        resolution: float | None = None,
        prepare_params: dict[str, Any] | None = None,
    ) -> GeoDataFrame[AssetSchema]:
        """Add a 'resolution' column to the search results based on the 'channel_id' column.

        If 'channel_id' is missing, use the provided resolution for all rows.
        If prepare_params contains resolution overrides for specific channel_ids, use those as a fallback:
        - Look for keys in prepare_params that match the pattern 'resolution_{channel_id}'.
        - If a resolution override is found for a channel_id, use it for rows with that channel_id where the
            initial resolution lookup returned None.

        Args:
            search_results: GeoDataFrame containing the search results with an optional 'channel_id' column.
            resolution: Default resolution to use if 'channel_id' is missing.
            prepare_params: Optional dictionary that may contain resolution overrides in the format
                'resolution_{channel_id}': value.

        Returns:
            GeoDataFrame with an added 'resolution' column based on 'channel_id' lookups and
            prepare_params overrides.
        """
        df = search_results.copy()
        if "channel_id" not in df.columns:
            if "resolution" not in df.columns:
                df["resolution"] = resolution
            elif resolution is not None:
                df["resolution"] = df["resolution"].fillna(resolution)
            return df

        # 1. Normalize channel_id
        channel_ids = pd.to_numeric(df["channel_id"], errors="coerce")

        if "resolution" not in df.columns:
            df["resolution"] = pd.Series(dtype=float, index=df.index)

        # 2. Fallback from prepare_params (vectorized)
        if prepare_params:
            fallback_map = {int(k.split("_")[1]): v for k, v in prepare_params.items() if k.startswith("resolution_")}
            fallback_series = channel_ids.map(fallback_map)  # pyright: ignore
            df["resolution"] = df["resolution"].fillna(fallback_series)  # pyright: ignore

        # 3. Final fallback → explicit resolution argument
        if resolution is not None:
            df["resolution"] = df["resolution"].fillna(resolution)

        return df

    @override
    def prepare_for_extraction(
        self,
        search_results: GeoDataFrame[AssetSchema],
        target_aoi: BaseGeometry | None = None,
        resolution: float | None = None,
        uri: str | None = None,
        prepare_params: dict[str, Any] | None = None,
    ) -> Sequence[ExtractionTask]:
        """Prepare extraction tasks by chunking grid cells into fixed-size batches."""
        if uri is None:
            raise ValueError("Default prepare_for_extraction requires uri to be defined.")

        df = self._add_resolution(search_results, resolution, prepare_params)
        if df["resolution"].isna().any():
            raise ValueError(
                "Resolution must be provided for all assets, either in search_results, prepare_params, or as default argument."
            )

        if "granule_id" not in df.columns:
            df["granule_id"] = df["href"].apply(lambda x: Path(x).name)

        prepare_params = prepare_params or {}
        cells_per_chunk: int = int(prepare_params.get("cells_per_chunk", 50))

        tasks: list[ExtractionTask] = []
        for granule_id, group in df.groupby("granule_id"):
            group_res = group["resolution"].iloc[0]

            if target_aoi is not None:
                aoi_geom = target_aoi
            elif hasattr(group, "union_all"):
                aoi_geom = group.union_all()
            else:
                aoi_geom = group.geometry.unary_union

            if aoi_geom is None or aoi_geom.is_empty:
                continue

            full_task = ExtractionTask(
                assets=cast(GeoDataFrame[AssetSchema], group),
                target_grid_d=self.target_grid_d,
                target_grid_overlap=self.target_grid_overlap,
                resolution=group_res,
                uri=uri,
                aoi=aoi_geom,
            )
            all_cells = list(full_task.overlapping_grid_cells)
            if not all_cells:
                continue

            cell_chunks = [all_cells[i : i + cells_per_chunk] for i in range(0, len(all_cells), cells_per_chunk)]
            total_chunks = len(cell_chunks)

            for chunk_idx, cells in enumerate(cell_chunks):
                task = ExtractionTask(
                    assets=cast(GeoDataFrame[AssetSchema], group),
                    target_grid_d=self.target_grid_d,
                    target_grid_overlap=self.target_grid_overlap,
                    resolution=group_res,
                    uri=uri,
                    aoi=aoi_geom,
                    task_context={
                        "prepare_params": prepare_params,
                        "granule_id": str(granule_id),
                        "chunk_id": chunk_idx,
                        "total_chunks": total_chunks,
                        "grid_cells": cells,
                    },
                )
                tasks.append(task)

        return tasks

    @override
    def extract_batches(
        self,
        extraction_task_batch: Sequence[ExtractionTask],
        extract_params: dict[str, Any] | None = None,
    ) -> GeoDataFrame[ArtifactSchema]:
        """Extract multiple granules in parallel via ProcessPool."""
        extract_params = extract_params or {}
        max_batch_workers = extract_params.get("max_batch_workers")
        if max_batch_workers is None:
            return super().extract_batches(extraction_task_batch, extract_params)

        results: list[GeoDataFrame[ArtifactSchema]] = []
        errors: list[str] = []

        tasks = [(self, batch, extract_params) for batch in extraction_task_batch]

        with ProcessPoolExecutor(max_workers=max_batch_workers) as executor:
            futures = {executor.submit(_extract_wrapper, t): i for i, t in enumerate(tasks)}

            for future in as_completed(futures):
                batch_idx = futures[future]
                try:
                    df = future.result()
                    results.append(df)
                except Exception as exc:
                    logger.error("batch_extract_failed", batch=batch_idx, error=str(exc))
                    errors.append(str(exc))

        if not results:
            raise RuntimeError(f"All {len(extraction_task_batch)} batches failed. Errors: {errors}")

        concatenated = pd.concat(results, ignore_index=True)
        validated = ArtifactSchema.validate(concatenated)
        return cast(GeoDataFrame[ArtifactSchema], validated)

    def extract(
        self,
        extraction_task: ExtractionTask,
        extract_params: Mapping[str, Any] | None = None,
    ) -> GeoDataFrame[ArtifactSchema]:
        """Extract using satpy Scene.resample() with pyresample AreaDefinitions.

        This is the *simplest* extraction path: for every grid cell we build a
        pyresample ``AreaDefinition`` from the cell's YAML, call
        ``scn.resample(area_def)``, and write the result to GeoTIFF.

        It is **much slower** than :meth:`_extract_odc` (one resample call per
        cell rather than per UTM zone), but produces the canonical pyresample
        nearest-neighbour output that can be used as a ground-truth reference.

        Args:
            extraction_task: The task containing assets and grid cells to extract.
            extract_params: Dictionary of parameters.

        Returns:
            GeoDataFrame containing references to extracted artifacts.
        """
        from pyresample.area_config import load_area_from_string
        from satpy.scene import Scene
        from aer.eoids import build_eoids_path

        first_row = extraction_task.assets.iloc[0]
        meta = create_metadata_from_row(first_row, extract_params, extraction_task)

        # Download from S3 (or copy if local)
        self._download_asset_safely(meta)

        logger.debug("file_downloaded", local_path=str(meta.local_path), engine="pyresample")

        nc_path = str(meta.local_path)
        reader = detect_reader(nc_path)
        info = parse_goes_filename(nc_path)
        scn = Scene(filenames=[nc_path], reader=reader)
        available_datasets = scn.available_dataset_names()

        channel_id_list = [info["channel_id"]] if info.get("channel_id") else []
        channel_names = map_channel_ids_to_satpy_names(channel_id_list, available_datasets)
        if not channel_names:
            raise ValueError(f"Could not map channel ID {info.get('channel_id')} to a dataset in {nc_path}")

        channel_name = channel_names[0]

        scn.load([channel_name], calibration=meta.calibration)

        grid_cells = self._get_grid_cells(extraction_task)

        combo = self._detect_combo(meta.href)
        combo_parts = combo.split("_")
        eoids_sat = f"{combo_parts[0]}_{combo_parts[1]}" if len(combo_parts) >= 2 else "unknown"
        eoids_prod = meta.collection.split("-")[-1]

        artifact_rows = []

        padding: int = int(extract_params.get("padding", 0))
        resampling: str = extract_params.get("resampling", "nearest")
        # cache_dir enables pyresample to persist resampler lookup tables to disk.
        # The first call for a given (source area, target area, resolution) is slow;
        # subsequent calls with the same parameters reload the cache and are ~instant.
        cache_dir: str | None = extract_params.get("cache_dir", None)

        for gc_ in grid_cells:
            area_def_obj = gc_.area_def(meta.resolution, padding=padding)
            utm_crs = gc_.utm_crs

            # Suppress the benign "you will likely lose important projection
            # information when converting to a PROJ string" warning that
            # pyproj emits whenever pyresample internally calls to_proj4().
            # Our UTM AreaDefinitions are well-defined and don't actually lose
            # meaningful precision in this conversion.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="You will likely lose important projection information",
                    category=UserWarning,
                    module="pyproj",
                )
                area_yaml = area_def_obj.to_yaml()
                target_area = load_area_from_string(area_yaml, area_def_obj.area_id)

                rsampled_scn = scn.resample(
                    target_area,
                    unload=False,
                    generate=False,
                    resampler=resampling,
                    **({"cache_dir": cache_dir} if cache_dir else {}),
                )
            cell_da = rsampled_scn[channel_name]  # .compute()
            cell_da = cell_da.rio.write_crs(utm_crs)

            output_path = build_eoids_path(
                local_dir=meta.local_dir,
                cell_id=gc_.id(),
                start_time=meta.start_time,
                end_time=meta.end_time,
                satellite=eoids_sat,
                product=eoids_prod,
                band=meta.dataset_name,
                resolution=meta.resolution,
            )

            if output_path.exists():
                area_name = gc_.area_name(meta.resolution)
                artifact_id = hashlib.md5(f"{meta.granule_id}_{area_name}".encode()).hexdigest()
                artifact = create_extraction_artifact(artifact_id, meta, output_path, gc_)
                artifact_rows.append(attrs.asdict(artifact))
                continue

            output_path.parent.mkdir(parents=True, exist_ok=True)
            cell_da.rio.to_raster(
                str(output_path),
                driver="GTiff",
                compress="deflate",
                predictor=3,
                zlevel=1,
            )

            area_name = gc_.area_name(meta.resolution)
            artifact_id = hashlib.md5(f"{meta.granule_id}_{area_name}".encode()).hexdigest()
            artifact = create_extraction_artifact(artifact_id, meta, output_path, gc_)
            artifact_rows.append(attrs.asdict(artifact))

        if not artifact_rows:
            raise ValueError(f"All grid cells failed for granule: {meta.granule_id}")

        self._cleanup_asset_safely(meta, extraction_task)

        gdf = gpd.GeoDataFrame(artifact_rows, geometry="geometry")
        return cast(GeoDataFrame[ArtifactSchema], ArtifactSchema.validate(gdf))

    def _download_asset_safely(self, meta: Any) -> None:
        """Download asset with a filelock to avoid corruption in multi-processing."""
        import filelock
        import s3fs
        import shutil

        meta.local_dir.mkdir(parents=True, exist_ok=True)
        lock_path = meta.local_path.with_suffix(".lock")

        with filelock.FileLock(str(lock_path)):
            if not meta.local_path.exists():
                if meta.href.startswith("s3://"):
                    fs = s3fs.S3FileSystem(anon=True)
                    fs.get(meta.href.replace("s3://", ""), str(meta.local_path))
                elif Path(meta.href).exists():
                    if Path(meta.href).absolute() != meta.local_path.absolute():
                        shutil.copy(meta.href, meta.local_path)
                else:
                    raise FileNotFoundError(f"Source file not found at {meta.href}")

    def _cleanup_asset_safely(self, meta: Any, extraction_task: ExtractionTask) -> None:
        """Safely clean up the downloaded asset after all chunks are processed."""
        import filelock

        chunk_id = extraction_task.task_context.get("chunk_id")
        total_chunks = extraction_task.task_context.get("total_chunks", 1)

        lock_path = meta.local_path.with_suffix(".lock")
        if total_chunks > 1 and chunk_id is not None:
            done_file = meta.local_path.with_suffix(f".chunk_{chunk_id}.done")
            done_file.touch()
            with filelock.FileLock(str(lock_path)):
                done_files = list(meta.local_path.parent.glob(f"{meta.local_path.stem}.chunk_*.done"))
                if len(done_files) >= total_chunks:
                    if meta.local_path.exists():
                        try:
                            meta.local_path.unlink()
                        except Exception:
                            pass
                    for df in done_files:
                        try:
                            df.unlink()
                        except Exception:
                            pass
                    try:
                        lock_path.unlink()
                    except Exception:
                        pass
        else:
            if meta.local_path.exists():
                try:
                    meta.local_path.unlink()
                except Exception:
                    pass

    @staticmethod
    def _detect_combo(href: str) -> str:
        """Helper to detect combo from href using utils."""
        return detect_combo(href)

    @staticmethod
    def _get_grid_cells(extraction_task: ExtractionTask) -> Sequence[Any]:
        """Return the grid cells for a task.

        Prefer ``task_context["grid_cells"]`` (set by :meth:`prepare_for_extraction`)
        so that engines use the exact, pre-computed subset of cells rather than
        re-deriving them from the AOI geometry (which can produce duplicate cells
        when the union of cell geometries expands the effective bounding box).

        Falls back to :attr:`ExtractionTask.overlapping_grid_cells` for tasks
        created outside the normal preparation flow.
        """
        cells = extraction_task.task_context.get("grid_cells")
        if cells is not None:
            return cells
        return extraction_task.overlapping_grid_cells
