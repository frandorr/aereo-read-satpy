# Examples — aereo-extract-satpy

This directory contains runnable examples demonstrating how to use the `aereo-extract-satpy` plugin.

## Prerequisites

1. **Install dependencies** from the workspace root:
   ```bash
   cd ..
   uv sync --all-extras
   ```

2. **Earthdata authentication** — required to query NASA archives for VIIRS data:
   - Create a `.env` file in the repo root (see `.env.example`), or
   - Create a `~/.netrc` file:
     ```bash
     echo "machine urs.earthdata.nasa.gov login YOUR_USER password YOUR_PASS" >> ~/.netrc
     chmod 600 ~/.netrc
     ```

3. **Disk space** — extracted outputs may require ~100–500 MB depending on the AOI and time range.

## Running an Example

```bash
uv run python examples/basic_extract.py
```

Extracted files will be written to `./extracted/viirs/` relative to the example script.

## Files

| File | Description |
|------|-------------|
| `basic_extract.py` | Full pipeline: search Earthdata for VIIRS granules, prepare extraction tasks, and extract with Satpy. |
