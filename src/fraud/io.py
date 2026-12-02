"""Read and write tables: Parquet when pyarrow is installed, pickle otherwise (same API either way)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def table_path(base: Path) -> Path:
    """`base` without an extension -> the file this environment will use."""
    return base.with_suffix(".parquet" if _has_pyarrow() else ".pkl")


def write_table(df: pd.DataFrame, base: Path) -> Path:
    path = table_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_pickle(path)
    return path


def read_table(base: Path) -> pd.DataFrame:
    path = table_path(base)
    if not path.exists():
        alt = base.with_suffix(".pkl" if path.suffix == ".parquet" else ".parquet")
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(f"{path} not found. Run `fraud demo` or `fraud train` first.")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_pickle(path)


def exists(base: Path) -> bool:
    return table_path(base).exists() or base.with_suffix(".pkl").exists() or base.with_suffix(".parquet").exists()
