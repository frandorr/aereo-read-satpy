# Contributing to aereo-extract-satpy

Thank you for your interest in contributing!

## General Guidelines

Please refer to the [AER core CONTRIBUTING.md](https://github.com/<org>/aer/blob/main/CONTRIBUTING.md) for:
- Reporting issues
- Development setup with uv and Polylith
- Pull request process
- Conventional Commits
- Code style (Ruff, basedpyright)

## Plugin-Specific Development

### Setup

```bash
git clone https://github.com/<org>/aereo-extract-satpy.git
cd aereo-extract-satpy
uv sync --all-extras
```

### Testing

```bash
uv run pytest
uv run ruff check .
```

This plugin depends on [Satpy](https://satpy.readthedocs.io/) and the `aer` core package. For full integration testing, install `aer` core in the same environment.

### Plugin Structure

- `components/aereo/extract_satpy/` — plugin implementation
- `projects/aereo-extract-satpy/` — publishable package metadata
- `test/components/aereo/extract_satpy/` — unit tests
