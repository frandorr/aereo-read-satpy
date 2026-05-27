# 🚀 aereo-extract-satpy

The `aereo-extract-satpy` plugin is an extraction component for the `aereo` ecosystem. It leverages the powerful `satpy` library to process, resample, and composite satellite data from various sources into consistent grid cells.

Powered by the [Polylith architecture](https://davidvujic.github.io/python-polylith-docs/setup/) and `uv`, this plugin simplifies the processing of diverse Earth Observation formats.

---

## ✨ Features

*   **satpy Integration**: Uses `satpy.Scene` to load and process complex satellite data formats (like NetCDF, native formats, etc).
*   **Advanced Resampling**: Supports `satpy` native resampling methods (e.g., nearest neighbor, bilinear) to reproject data onto standardized grids.
*   **Compositing**: Can generate custom RGB composites and indices defined in `satpy` before exporting.
*   **EOIDS Output**: Outputs standard artifacts following the EOIDS directory and filename conventions (`loc > date > sat`).

---

## 📖 Usage Example

```python
from datetime import datetime, timezone
from pathlib import Path
from shapely.geometry import box
from aereo.client import AereoClient
from aereo.interfaces import AereoProfile, GridConfig

# Define an AOI over the Atlantic Ocean
aoi = box(-60, 30, -50, 40)

# 1. Create a profile that searches Earthdata and extracts with Satpy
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

# 2. Search for granules
client = AereoClient()
search_results = client.search(
    profiles=[profile],
    intersects=aoi,
    start_datetime=datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc),
    end_datetime=datetime(2025, 6, 2, 0, 0, tzinfo=timezone.utc),
)

# 3. Prepare extraction tasks
output_dir = Path("./extracted/viirs")
tasks = client.prepare_for_extraction(
    search_results,
    profiles=[profile],
    uri=str(output_dir),
    grid_config=GridConfig(target_grid_dist=10_000),
    target_aoi=aoi,
)

# 4. Extract artifacts using the Satpy engine
from aereo.backends import LocalProcessBackend
backend = LocalProcessBackend(max_workers=2)
artifacts = client.execute_tasks(tasks, backend=backend)

print(f"Extracted {len(artifacts)} artifacts")
print(artifacts[["product", "cell_id", "path"]].head())
```

---

## 🏗️ Architecture

### Source files

The plugin is split into four focused modules so each phase of the extraction pipeline is easy to find and test:

| File | Responsibility |
|------|----------------|
| `core.py` | `SatpyExtractor` class and the thin `extract()` orchestrator that wires the other modules together. |
| `config.py` | `SatpyConfig` frozen dataclass and `resolve_config()` — centralises all parameter resolution from `ExtractionTask` + `extract_params`. |
| `io.py` | `download_assets()`, `extract_archives()`, and `cleanup_assets()` — handles downloads, ZIP → SEN3 expansion, and temp-file cleanup. |
| `scene.py` | `build_scene()` ( Scene init + dataset validation), `process_cells()` (per-cell resample, stack, write, artifact creation), and `_crop_swath_to_cells()` — all satpy-specific work lives here. |

### Workspace layout

This repository follows the **Polylith** workspace structure:

*   **Components**: Core logic is located in `components/aereo/extract_satpy/`.
*   **Projects**: The deployable PyPI package is defined in `projects/aereo-extract-satpy/`.
*   **Tests**: Unit and integration tests in `test/`.

---

## 🛠️ Development Workflow

### 1. Setup
Initialize the environment and dependencies:
```bash
uv sync
```

### 2. Workspace Status
Check the status of components and projects:
```bash
uv run poly info
```

### 3. Running Tests
```bash
# Run all tests
uv run pytest

# Run only fast, mocked tests
uv run pytest -m "not integration"
```

---

## 🚀 Releasing

This plugin uses [Conventional Commits](https://www.conventionalcommits.org/) and `python-semantic-release` for automated versioning.

1.  Commit changes with prefixes like `feat:`, `fix:`, or `chore:`.
2.  Run the release script:
    ```bash
    python3 .agents/scripts/release.py aereo-extract-satpy
    ```

The CI/CD pipeline in `.github/workflows/release.yml` will automatically build and publish the package to PyPI upon new tag creation.

---

## 📜 License

This project is licensed under the [Apache License 2.0](LICENSE).