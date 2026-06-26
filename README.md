# 🚀 aereo-read-satpy

The `aereo-read-satpy` plugin is an extraction component for the `aereo` ecosystem. It leverages the powerful `satpy` library to process, resample, and composite satellite data from various sources into consistent grid cells.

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
from aereo.read_satpy import read_satpy
from aereo.interfaces import ExtractionTask

# Call it with an ExtractionTask
ds = read_satpy(task, reader="viirs_l1b", calibration="reflectance", wishlist=["I01", "I02"])
print(ds)
```

Hydra configuration:

```yaml
read:
  _target_: aereo.read_satpy.core:read_satpy
  _partial_: true
  reader: viirs_l1b
  calibration: reflectance
  wishlist: ["I01", "I02"]
```

---

## 🏗️ Architecture

### Source files

The plugin code is contained in:

| File | Responsibility |
|------|----------------|
| `core.py` | `read_satpy` Reader function — downloads assets, builds a satpy Scene, loads variables, and returns an `xarray.Dataset`. |

### Workspace layout

This repository follows the **Polylith** workspace structure:

*   **Components**: Core logic is located in `components/aereo/read_satpy/`.
*   **Projects**: The deployable PyPI package is defined in `projects/aereo-read-satpy/`.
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
    python3 .agents/scripts/release.py aereo-read-satpy
    ```

The CI/CD pipeline in `.github/workflows/release.yml` will automatically build and publish the package to PyPI upon new tag creation.

---

## 📜 License

This project is licensed under the [Apache License 2.0](LICENSE).