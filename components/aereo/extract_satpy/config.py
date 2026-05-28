from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import attrs
import cattrs
from aereo.interfaces import ExtractionTask
from attrs import field, frozen, validators
from shapely.geometry.base import BaseGeometry


@attrs.frozen
class SatpyConfig:
    """All configuration resolved from task + extract_params.

    Attributes:
        variables: List of dataset variables to extract.
        joined_collection: Collection identifier used in filenames.
        reader: Satpy reader name (``None`` for auto-detection).
        resampling: Resampling algorithm (e.g. ``"nearest"``).
        padding: Pixel padding around each grid cell.
        margin: Geographic margin in CRS units.
        calibration: Satpy calibration mode.
        cache_dir: Optional local cache for downloaded assets.
        downloader: Optional custom downloader callable.
        conform_to_shape: Optional forced output shape ``(height, width)``.
        delay_writes: Defer raster I/O to a single ``dask.compute`` call.
        predictor: Optional GDAL TIFF predictor override.
        zlevel: DEFLATE compression level.
        download_workers: Max threads for concurrent asset downloads.
    """

    variables: list[str]
    joined_collection: str
    reader: str | None
    resampling: str
    padding: int
    margin: float
    calibration: str
    cache_dir: str | None
    downloader: Any | None
    conform_to_shape: tuple[int, int] | None
    delay_writes: bool = False
    predictor: int | None = None
    zlevel: int = 1
    download_workers: int | None = None


def resolve_config(
    extraction_task: ExtractionTask,
    extract_params: dict[str, Any],
) -> SatpyConfig:
    """Build a :class:`SatpyConfig` from *extraction_task* and *extract_params*.

    Args:
        extraction_task: The extraction task containing profile, assets, and grid config.
        extract_params: Additional parameters forwarded from the engine (e.g.
            ``downloader``, ``cache_dir``).

    Returns:
        Resolved ``SatpyConfig`` ready for use by the extractor.

    Raises:
        ValueError: If no variables can be resolved from the profile or params.
    """
    params = dict(extract_params)

    # Gather all collections present in the task
    all_collections = list(extraction_task.assets["collection"].unique())
    # Use '+' as separator (not ',') because this string flows into EOIDS
    # filenames via the prod-<value> field, and commas in paths break
    # rasterio's format detection.
    joined_collection = "+".join(sorted(all_collections))

    # Determine target variables from profile for all collections
    variables: list[str] = []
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

    # Resolve downloader with per-profile precedence
    from aereo.interfaces import Extractor

    downloader = Extractor.resolve_downloader(extraction_task, extract_params)

    return SatpyConfig(
        variables=variables,
        joined_collection=joined_collection,
        reader=params.get("reader"),
        resampling=params.get("resampling", "nearest"),
        padding=extraction_task.profile.padding or 0,
        margin=extraction_task.grid_config.target_grid_margin,
        calibration=params.get("calibration", "counts"),
        cache_dir=params.get("cache_dir"),
        downloader=downloader,
        conform_to_shape=extraction_task.profile.conform_to,
        delay_writes=params.get("delay_writes", False),
        predictor=params.get("predictor"),
        zlevel=params.get("zlevel", 1),
        download_workers=params.get("download_workers"),
    )


@frozen
class ExtractionArtifact:
    """Represents a single extracted raster artifact and its spatial metadata.

    This object is returned by :func:`create_extraction_artifact` and
    consumed by the AER engine to register the output in the artifact store.
    """

    id: str = field(validator=validators.instance_of(str))
    source_ids: str
    start_time: datetime
    end_time: datetime
    uri: str = field(validator=validators.instance_of(str))
    geometry: BaseGeometry
    collection: str
    grid_cell: str
    grid_dist: float
    cell_geometry: BaseGeometry
    cell_utm_crs: str
    cell_utm_footprint: BaseGeometry


@frozen
class SatpyExtractionMetadata:
    """Per-granule metadata needed to build :class:`ExtractionArtifact` instances.

    Created from the first asset row of an extraction task and reused
    across all grid cells for that granule.
    """

    granule_id: str
    dataset_name: str
    collection: str
    start_time: datetime
    end_time: datetime
    source_ids: str
    href: str
    resolution: int
    local_path: Path = field(converter=Path)
    local_dir: Path = field(converter=Path)
    calibration: str = field(default="counts")


# Create a converter instance for handling the structure
converter = cattrs.Converter()
converter.register_structure_hook(datetime, lambda v, _: v if isinstance(v, datetime) else datetime.fromisoformat(v))
converter.register_structure_hook(BaseGeometry, lambda v, _: v)


def build_meta_params(config: SatpyConfig) -> dict[str, Any]:
    """Build the minimal parameter dict for metadata creation.

    Args:
        config: Resolved Satpy configuration.

    Returns:
        Dictionary with ``dataset_name`` and ``calibration`` keys.
    """
    return {
        "dataset_name": config.variables[0] if config.variables else "unknown",
        "calibration": config.calibration,
    }


def _first_variable(config: SatpyConfig) -> str | None:
    """Return the first configured variable, or ``None`` if empty."""
    return config.variables[0] if config.variables else None


def create_extraction_artifact(
    artifact_id: str,
    meta: SatpyExtractionMetadata,
    output_path: Path,
    gc_: Any,
) -> ExtractionArtifact:
    """Create an :class:`ExtractionArtifact` from metadata and a grid cell.

    Args:
        artifact_id: Unique identifier for the artifact.
        meta: Granule metadata shared across all grid cells.
        output_path: Filesystem path where the raster was written.
        gc_: Grid-cell object providing geometry and UTM metadata.

    Returns:
        Populated ``ExtractionArtifact`` instance.
    """
    data = {
        "id": artifact_id,
        "source_ids": meta.source_ids,
        "start_time": meta.start_time,
        "end_time": meta.end_time,
        "uri": str(output_path),
        "geometry": gc_.geom,
        "collection": meta.collection,
        "grid_cell": gc_.id(),
        "grid_dist": float(gc_.D),
        "cell_geometry": gc_.geom,
        "cell_utm_crs": str(gc_.utm_crs),
        "cell_utm_footprint": gc_.utm_footprint,
    }
    return converter.structure(data, ExtractionArtifact)


def create_metadata_from_row(
    row: Any,
    extra_params: dict,
    extraction_task: Any,
    dataset_name: str | None = None,
    collection: str | None = None,
) -> SatpyExtractionMetadata:
    """Prepare :class:`SatpyExtractionMetadata` from a task asset row and parameters.

    Args:
        row: A single asset row (e.g. from ``task.assets.iloc[i]``).
        extra_params: Dictionary with ``dataset_name`` and ``calibration`` keys.
        extraction_task: The parent extraction task (used for resolution, URI, etc.).
        dataset_name: Optional override for the dataset name.
        collection: Optional override for the collection identifier.

    Returns:
        Populated ``SatpyExtractionMetadata`` instance.
    """
    if dataset_name is None:
        dataset_name = extra_params.get("dataset_name", "unknown")

    data = {
        "granule_id": row.get("granule_id", Path(row["href"]).name),
        "dataset_name": dataset_name,
        "collection": collection if collection is not None else row["collection"],
        "start_time": row["start_time"],
        "end_time": row["end_time"],
        "source_ids": ",".join(extraction_task.assets["id"].astype(str).tolist()),
        "href": row["href"],
        "resolution": int(extraction_task.profile.resolution),
        "local_path": Path(extraction_task.uri).absolute() / Path(row["href"]).name,
        "local_dir": Path(extraction_task.uri).absolute(),
        "calibration": extra_params.get("calibration", "counts"),
    }

    return converter.structure(data, SatpyExtractionMetadata)
