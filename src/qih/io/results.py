"""Writing numerical results with reproducibility metadata (PRD Sec. 14).

Three formats are supported: ``csv``, ``json`` and ``npz``.  Every file carries
enough metadata to reproduce the calculation: the model parameters, the
numerical settings (grid sizes, tolerances, ranges), the code version, the
equations of the article that were evaluated, and a UTC timestamp.

* **CSV** — metadata as ``# key: value`` comment lines above the header, so the
  file remains readable by ``pandas.read_csv(..., comment="#")``.
* **JSON** — ``{"metadata": {...}, "data": {column: [...]}}``.
* **NPZ** — one array per column plus a ``__metadata__`` 0-d array holding the
  JSON-encoded metadata.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["ResultTable", "save_table", "SUPPORTED_FORMATS"]

SUPPORTED_FORMATS: tuple[str, ...] = ("csv", "json", "npz")


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays and paths into JSON-serialisable objects."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class ResultTable:
    """A named set of equal-length columns plus reproducibility metadata.

    Parameters
    ----------
    name:
        Base file name (without extension), e.g. ``"phase_transition"``.
    columns:
        Mapping ``column name -> 1-D sequence``.  All columns must have the same
        length.
    metadata:
        Free-form mapping; standard keys (``created_utc``, ``qih_version``) are
        added automatically.
    """

    def __init__(
        self,
        name: str,
        columns: Mapping[str, Sequence[Any]],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not columns:
            raise ValueError("a result table needs at least one column")
        arrays = {key: np.asarray(value) for key, value in columns.items()}
        lengths = {key: arr.shape[0] for key, arr in arrays.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"columns have mismatched lengths: {lengths}")

        from .. import __version__

        self.name = name
        self.columns = arrays
        self.metadata: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "qih_version": __version__,
            "n_rows": next(iter(lengths.values())),
        }
        if metadata:
            self.metadata.update({str(k): _jsonable(v) for k, v in metadata.items()})

    def __len__(self) -> int:
        return int(self.metadata["n_rows"])

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(self.columns)

    # -- writers ------------------------------------------------------------

    def write_csv(self, path: Path) -> Path:
        """Write CSV with ``#``-prefixed metadata lines above the header."""
        lines = [f"# {key}: {json.dumps(_jsonable(value))}" for key, value in self.metadata.items()]
        header = ",".join(self.columns)
        rows = np.column_stack([np.asarray(col, dtype=object) for col in self.columns.values()])
        body = ["\n".join(",".join(_format_cell(v) for v in row) for row in rows)]
        path.write_text("\n".join(lines + [header] + body) + "\n", encoding="utf-8")
        return path

    def write_json(self, path: Path) -> Path:
        """Write ``{"metadata": ..., "data": ...}``."""
        payload = {
            "metadata": _jsonable(self.metadata),
            "data": {key: _jsonable(value) for key, value in self.columns.items()},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def write_npz(self, path: Path) -> Path:
        """Write a compressed ``.npz`` with a ``__metadata__`` JSON entry."""
        payload = dict(self.columns)
        payload["__metadata__"] = np.array(json.dumps(_jsonable(self.metadata)))
        np.savez_compressed(path, **payload)
        return path


def _format_cell(value: Any) -> str:
    """Render one CSV cell without premature rounding (PRD Sec. 11.2)."""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def save_table(
    table: ResultTable,
    output_dir: Path | str,
    formats: Sequence[str] = ("csv",),
) -> list[Path]:
    """Write ``table`` into ``output_dir`` in each requested format.

    Parameters
    ----------
    formats:
        Any subset of :data:`SUPPORTED_FORMATS`, or ``("all",)``.

    Returns
    -------
    The list of written paths.
    """
    requested = tuple(SUPPORTED_FORMATS) if tuple(formats) == ("all",) else tuple(formats)
    unknown = [f for f in requested if f not in SUPPORTED_FORMATS]
    if unknown:
        raise ValueError(f"unsupported format(s) {unknown}; choose from {SUPPORTED_FORMATS}")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in requested:
        path = directory / f"{table.name}.{fmt}"
        writer = {"csv": table.write_csv, "json": table.write_json, "npz": table.write_npz}[fmt]
        written.append(writer(path))
    return written
