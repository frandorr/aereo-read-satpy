"""
Basic extraction example for aereo-extract-satpy.

Runs the full AER pipeline:
1. Search Earthdata for VIIRS VNP02IMG granules over the Atlantic.
2. Prepare extraction tasks on a 10 km grid.
3. Extract artifacts using the Satpy engine.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from shapely.geometry import box
from aereo.client import AereoClient
from aereo.backends import LocalProcessBackend
from aereo.interfaces import AereoProfile, GridConfig


def main():
    # Check for Earthdata credentials
    if not (
        (os.getenv("EARTHDATA_USERNAME") and os.getenv("EARTHDATA_PASSWORD"))
        or os.path.exists(os.path.expanduser("~/.netrc"))
    ):
        print("Warning: Earthdata credentials not found.")
        print("Set EARTHDATA_USERNAME / EARTHDATA_PASSWORD env vars or create ~/.netrc")
        return

    # Define an AOI over the Atlantic Ocean
    aoi = box(-60, 30, -50, 40)

    # Create a profile that searches Earthdata and extracts with Satpy
    profile = AereoProfile(
        name="viirs_i1_band",
        resolution=375,
        collections={"VNP02IMG": ["I01"]},
        extract_params={
            "reader": "viirs_l1b",
            "calibration": "reflectance",
            "resampling": "nearest",
        },
        plugin_hints={
            "search": "search_earthaccess",
            "extract": "extract_satpy",
        },
    )

    # 1. Search for granules
    client = AereoClient()
    search_results = client.search(
        profiles=[profile],
        intersects=aoi,
        start_datetime=datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc),
        end_datetime=datetime(2025, 6, 2, 0, 0, tzinfo=timezone.utc),
    )
    print(f"Found {len(search_results)} granules")

    if len(search_results) == 0:
        print("No granules found. Try a different date or AOI.")
        return

    # 2. Prepare extraction tasks
    output_dir = Path("./extracted/viirs")
    tasks = client.prepare_for_extraction(
        search_results,
        profiles=[profile],
        uri=str(output_dir),
        grid_config=GridConfig(target_grid_dist=10_000),
        target_aoi=aoi,
    )
    print(f"Prepared {len(tasks)} extraction tasks")

    if len(tasks) == 0:
        print("No extraction tasks prepared.")
        return

    # 3. Extract artifacts using the Satpy engine
    backend = LocalProcessBackend(max_workers=2)
    artifacts = client.execute_tasks(tasks, backend=backend)
    print(f"Extracted {len(artifacts)} artifacts")
    if len(artifacts) > 0:
        print(artifacts[["product", "cell_id", "path"]].head())


if __name__ == "__main__":
    main()
