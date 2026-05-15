from __future__ import annotations

from typing import Any

import attrs

from aer.interfaces import ExtractionTask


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
        raise ValueError(
            f"No variables found in profile or params for collections {joined_collection}"
        )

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
    )
