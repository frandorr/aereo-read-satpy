import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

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


def validate_channel_id(instance, attribute, value):
    if not value or value == "None":
        raise ValueError("channel_id is required and cannot be empty")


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
    channel_id: str = field(validator=validate_channel_id)
    collection: str
    start_time: datetime
    end_time: datetime
    source_ids: str
    href: str
    resolution: int
    local_path: Path = field(converter=Path)
    local_dir: Path = field(converter=Path)
    calibration: str = field(default="counts")

    @property
    def dataset_name(self) -> str:
        """Derive satpy dataset name (e.g. 'C01') from channel_id."""
        if self.channel_id.isdigit():
            return f"C{int(self.channel_id):02d}"
        return self.channel_id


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
        "channel_id": str(row.get("channel_id")),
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


def map_channel_ids_to_satpy_names(channel_ids: Sequence[str], available_names: Sequence[str]) -> Sequence[str]:
    """Map channel IDs to satpy dataset names."""
    result: list[str] = []
    for cid in channel_ids:
        if cid in available_names:
            result.append(cid)
        elif cid.isdigit():
            padded = f"C{int(cid):02d}"
            if padded in available_names:
                result.append(padded)
    return result


def parse_goes_filename(filename: str) -> dict[str, Any]:
    """Parse start/end times and band channel ID from a GOES-R filename."""
    match = re.search(r"_s(\d{13})\d*_e(\d{13})\d*_c(\d{13})\d*\.nc", filename)
    if not match:
        return {}

    start_str = match.group(1)
    end_str = match.group(2)

    try:
        start_time = datetime.strptime(start_str, "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
        end_time = datetime.strptime(end_str, "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return {}

    # Extract band/channel ID from the filename (e.g. C01 → "1", C13 → "13")
    band_match = re.search(r"-M\d+C(\d+)", filename)
    channel_id = str(int(band_match.group(1))) if band_match else None

    # Extract satellite ID (e.g. G16)
    sat_match = re.search(r"_G(\d+)_", filename)
    sat_id = int(sat_match.group(1)) if sat_match else None

    if sat_id in [16, 19]:
        sat = "goes_east"
    elif sat_id in [17, 18]:
        sat = "goes_west"
    else:
        sat = "unknown"

    # Extract product/collection
    product_match = re.search(r"OR_(.*?)-M\d+C\d+", filename)
    if product_match:
        product = product_match.group(1)
    else:
        product = "unknown"

    domain = _parse_domain(product).lower() if product != "unknown" else "unknown"

    return {
        "start_time": start_time,
        "end_time": end_time,
        "channel_id": channel_id,
        "sat_id": sat_id,
        "sat": sat,
        "product": product,
        "domain": domain,
    }


def _parse_domain(collection: str) -> str:
    """Parse the domain from a GOES product collection name."""
    if not collection:
        return "unknown"
    domain = collection[-1]
    if domain in ["C", "F", "M"]:
        return domain
    if "GLM-L2-LCFA" in collection:
        return "F"
    return "unknown"
