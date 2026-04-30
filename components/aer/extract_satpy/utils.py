import re
from datetime import datetime
from pathlib import Path
from typing import Any

import cattrs
from attrs import field, frozen, validators

from shapely.geometry.base import BaseGeometry

L1B_PATTERN = re.compile(r"ABI-L1b-Rad[CF]")
L2_AOD_PATTERN = re.compile(r"ABI-L2-AOD[CF]")
L2_BRF_PATTERN = re.compile(r"ABI-L2-BRF[CF]")

KNOWN_GOES_SHAPES: dict[int, tuple[int, int]] = {
    # Full Disk
    21696 * 21696: (21696, 21696),  # 0.5 km (C01, C03)
    10848 * 10848: (10848, 10848),  # 1 km   (C02)
    5424 * 5424: (5424, 5424),  # 2 km   (all others)
    # CONUS
    3000 * 5000: (3000, 5000),  # 0.5 km
    1500 * 2500: (1500, 2500),  # 1 km
    750 * 1250: (750, 1250),  # 2 km
}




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


def create_metadata_from_row(row: Any, extra_params: dict, extraction_task: Any) -> SatpyExtractionMetadata:
    """Prepare SatpyExtractionMetadata from a task asset row and parameters."""
    data = {
        "granule_id": row.get("granule_id", Path(row["href"]).name),
        "dataset_name": extraction_task.task_context.get("dataset_name") or extra_params.get("dataset_name", "unknown"),
        "collection": row["collection"],
        "start_time": row["start_time"],
        "end_time": row["end_time"],
        "source_ids": ",".join(extraction_task.assets["id"].astype(str).tolist()),
        "href": row["href"],
        "resolution": int(extraction_task.resolution),
        "local_path": Path(extraction_task.uri).absolute() / Path(row["href"]).name,
        "local_dir": Path(extraction_task.uri).absolute(),
        "calibration": extra_params.get("calibration", "counts"),
    }

    return converter.structure(data, SatpyExtractionMetadata)


def detect_reader(filename: str) -> str | None:
    """Detect the satpy reader based on the filename."""
    if L1B_PATTERN.search(filename):
        return "abi_l1b"
    if L2_BRF_PATTERN.search(filename):
        return "abi_l2_brf_nc"
    if L2_AOD_PATTERN.search(filename):
        return "abi_l2_nc"
    return None


def detect_combo(href: str) -> str:
    """Detect the satellite/domain combo from a filename.

    Example: ...OR_ABI-L1b-RadF-M6C01_G19... → goes_east_f
    """
    name = Path(href).name.lower()

    # Map satellite number → orbital position.
    if "g16" in name or "g19" in name:
        sat = "goes_east"
    elif "g17" in name or "g18" in name:
        sat = "goes_west"
    else:
        sat = "unknown"

    # Product/Domain
    if "radf" in name:
        domain = "f"
    elif "radc" in name:
        domain = "c"
    elif "radm" in name:
        domain = "m"
    else:
        domain = "unknown"

    return f"{sat}_{domain}"



