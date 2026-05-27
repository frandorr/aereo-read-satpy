#!/usr/bin/env python3
"""Minimal test extraction with satpy extractor for GOES-19."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import geopandas as gpd
from shapely import wkt

from aereo.client import AereoClient
from aereo.backends import LocalProcessBackend
from aereo.interfaces import AereoProfile, GridConfig


def _load_aoi(aoi_path: Path | None) -> object:
    """Load AOI from geojson or fall back to an inline WKT polygon."""
    if aoi_path is not None and aoi_path.exists():
        gdf = gpd.read_file(str(aoi_path))
        return gdf.geometry.iloc[0]
    # Default AOI: Bari, Italy (approx)
    default_wkt = (
        "POLYGON ((16.8 41.0, 17.2 41.0, 17.2 40.9, 16.8 40.9, 16.8 41.0))"
    )
    print(f"Warning: AOI file not found at {aoi_path}, using default WKT polygon.")
    return wkt.loads(default_wkt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run satpy extraction test")
    parser.add_argument(
        "--aoi",
        type=Path,
        default=None,
        help="Path to AOI geojson file (defaults to inline Bari, Italy polygon)",
    )
    args = parser.parse_args()

    # --- Configuration ---
    BAND = "C07"  # GOES ABI band (C01-C16 for L1b)
    DATE_START = datetime(2026, 4, 1, 15, 0, tzinfo=timezone.utc)
    DATE_END = datetime(2026, 4, 1, 15, 2, tzinfo=timezone.utc)

    # Load AOI
    aoi = _load_aoi(args.aoi.resolve() if args.aoi is not None else None)

    # --- Client Setup ---
    client = AereoClient()

    # --- Search using aws-goes ---
    print("Searching...", flush=True)
    profiles = [
        AereoProfile(
            name="goes_band",
            resolution=2000,
            collections={"ABI-L1b-RadF": [BAND]},
            plugin_hints={"search": "search_aws_goes", "extract": "extract_satpy"},
            search_params={"satellite": "GOES-19"},
            extract_params={
                "reader": "abi_l1b",
                "padding": 0,
                "resampling": "nearest",
                "calibration": "radiance",
                "satellite": "G19",
            },
        )
    ]
    results = client.search(
        profiles=profiles,
        start_datetime=DATE_START,
        end_datetime=DATE_END,
        intersects=aoi,
    )

    print(f"Found {len(results)} results", flush=True)

    if len(results) == 0:
        print("No results found. Check your search parameters.")
        return

    # --- Prepare Extraction ---
    uri = "extract_test_satpy"

    grid = GridConfig(
        target_grid_dist=100000,
        target_grid_overlap=False,
    )

    tasks = client.prepare_for_extraction(
        results,
        profiles=profiles,
        uri=uri,
        grid_config=grid,
        target_aoi=aoi,
        cells_per_chunk=10,
    )

    print(f"Prepared {len(tasks)} extraction tasks", flush=True)

    # --- Clean and Extract ---
    uri_path = Path(uri)
    if uri_path.exists():
        shutil.rmtree(uri_path)
    uri_path.mkdir(parents=True)

    print("Extracting...", flush=True)
    start_time = time.time()

    backend = LocalProcessBackend(max_workers=2)
    results_df = client.execute_tasks(tasks, backend=backend)

    end_time = time.time()
    print(f"Extraction took {end_time - start_time:.2f}s")
    print(f"Extracted {len(results_df)} artifacts")

    # --- Show results ---
    if len(results_df) > 0:
        print(results_df[["id", "collection", "grid_cell", "uri"]].head())


if __name__ == "__main__":
    main()
