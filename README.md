# 🚀 aereo-read-satpy

The `aereo-read-satpy` plugin is a **reader** for the `aereo` ecosystem. It uses the [`satpy`](https://satpy.readthedocs.io/) library to load satellite data from various Earth Observation formats and returns a consistent `xarray.Dataset` for downstream pipeline stages.

Powered by the [Polylith architecture](https://davidvujic.github.io/python-polylith-docs/setup/) and `uv`, this plugin focuses on reading diverse satellite formats and handing the resulting dataset off to other AEREO stages (resampling, processing, writing, etc.).

---

## ✨ Features

*   **satpy Integration**: Uses `satpy.Scene` to load complex satellite data formats (e.g., NetCDF, native instrument formats).
*   **Reader Configuration**: Passes through standard Satpy reader options such as `reader`, `wishlist`, `calibration`, `resolution`, and `reader_kwargs`.
*   **AOI Cropping**: Crops loaded data to the task's area of interest before returning the dataset.
*   **Asset Download Handling**: Downloads and extracts task assets so Satpy can read them locally.
*   **EOIDS Output**: When used in a full AEREO pipeline, outputs standard artifacts following the EOIDS directory and filename conventions (`loc > date > sat`).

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
| `core.py` | `read_satpy` Reader function — downloads assets, builds a Satpy `Scene`, loads variables, crops to the task AOI, and returns an `xarray.Dataset`. |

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

The release workflow in `.github/workflows/release.yml` will automatically build and publish the package to PyPI upon new tag creation.

---

## 📜 License

This project is licensed under the [GNU General Public License v3.0 or later](LICENSE), the same license as its satpy dependency.
