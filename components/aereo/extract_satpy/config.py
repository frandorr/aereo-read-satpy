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
    """All configuration resolved from task + extract_params."""

    variables: list[str]
    joined_collection: str
    reader: str | None
    resampling: str
    padding: int
    margin: float
    calibration: str
    cache_dir: str | None
    downloader: Any | None
    s3_client: Any | None
    http_session: Any | None
    conform_to_shape: tuple[int, int] | None
    delay_writes: bool = False
    predictor: int | None = None
    zlevel: int = 1


def resolve_config(
    extraction_task: ExtractionTask,
    extract_params: dict[str, Any],
) -> SatpyConfig:
    """Build a :class:`SatpyConfig` from *extraction_task* and *extract_params*."""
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
    downloader = extraction_task.profile.downloader or extract_params.get("downloader")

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
        s3_client=params.get("s3_client"),
        http_session=params.get("http_session"),
        conform_to_shape=extraction_task.profile.conform_to,
        delay_writes=params.get("delay_writes", False),
        predictor=params.get("predictor"),
        zlevel=params.get("zlevel", 1),
    )


@frozen
class ExtractionArtifact:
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


def create_extraction_artifact(
    artifact_id: str,
    meta: SatpyExtractionMetadata,
    output_path: Path,
    gc_: Any,
) -> ExtractionArtifact:
    """Helper to create an ExtractionArtifact from metadata and a grid cell."""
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
    """Prepare SatpyExtractionMetadata from a task asset row and parameters."""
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
