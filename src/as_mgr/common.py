"""Shared infrastructure used by every command in this toolkit.

The functions here deliberately handle the unglamorous parts of reproducible
analysis: reading YAML, validating paths, hashing inputs, creating output
directories, and writing a machine-readable run manifest. Keeping this logic
in one module means every command behaves predictably for people and agents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy
import pandas
import scipy
import statsmodels
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping and reject empty or non-mapping configuration."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {source}")
    with source.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError("The YAML document must contain a mapping at its top level")
    return value


def require_keys(mapping: dict[str, Any], keys: Iterable[str], context: str) -> None:
    """Raise a readable error when required configuration fields are absent."""
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f"Missing required {context} field(s): {', '.join(missing)}")


def ensure_parent(path: str | Path) -> Path:
    """Create an output file's parent directory and return a Path object."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate an input hash without loading a potentially huge file at once."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    output: str | Path,
    *,
    command_name: str,
    config: dict[str, Any],
    inputs: Iterable[str | Path],
    outputs: Iterable[str | Path],
) -> Path:
    """Write a provenance record beside an analysis output.

    Hashes make it possible to determine whether a later run truly used the
    same inputs. Missing optional inputs are recorded rather than silently
    ignored. The manifest contains no biological interpretation.
    """
    manifest_path = ensure_parent(output)
    input_rows = []
    for item in inputs:
        path = Path(item)
        input_rows.append(
            {
                "path": str(path.resolve()),
                "exists": path.exists(),
                "sha256": sha256(path) if path.is_file() else None,
            }
        )
    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command_name": command_name,
        "argv": sys.argv,
        "configuration": config,
        "inputs": input_rows,
        "outputs": [str(Path(item).resolve()) for item in outputs],
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest_path


def config_parser(description: str) -> argparse.ArgumentParser:
    """Return the consistent command-line interface used by YAML commands."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        help="YAML configuration file. See the examples directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and inputs, print the planned work, and exit.",
    )
    return parser


def print_plan(name: str, config: dict[str, Any]) -> None:
    """Print normalized JSON because it is easy for people and agents to parse."""
    print(json.dumps({"command": name, "configuration": config}, indent=2, sort_keys=True))


def apply_plot_style(font_size: float = 8.0) -> None:
    """Apply restrained defaults appropriate for editable vector figures."""
    matplotlib.rcParams.update(
        {
            # DejaVu Sans ships with Matplotlib on Linux, macOS, and Windows,
            # avoiding silent font substitution in automated workflows.
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": False,
        }
    )
