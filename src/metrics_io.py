"""Merge results into outputs/metrics/metrics.json (single source of truth) + provenance helpers."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

METRICS_PATH = Path("outputs/metrics/metrics.json")


def sha256_file(path: Path) -> str:
    """Hash a file so metrics can be tied to the exact model/data file they came from."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(files: Dict[str, Path], seed: int, config: Dict[str, Any]) -> Dict[str, Any]:
    """Who/what/when produced a result: file hashes, timestamp, seed, config, package versions."""
    import numpy, pandas, sklearn, xgboost
    return {
        "file_sha256": {k: sha256_file(Path(v)) for k, v in files.items()},
        "run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "config": config,
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "pandas": pandas.__version__, "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
    }


def update_metrics(section: str, values: Dict[str, Any], prov: Optional[Dict[str, Any]] = None,
                   path: Path = METRICS_PATH) -> None:
    """Write `values` (+ provenance) under `section`, keeping the other sections in the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[section] = {**values, **({"provenance": prov} if prov else {})}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
