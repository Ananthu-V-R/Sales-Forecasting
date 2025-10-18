from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
# Removed Pydantic model - using direct validation instead


def load_csv(
    path: str | Path,
    time_col: str = "date",
    target_col: str = "sales",
    parse_dates: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load a CSV file and ensure datetime for the time column."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    parse_dates = parse_dates or [time_col]
    df = pd.read_csv(csv_path)
    if time_col in parse_dates:
        df[time_col] = pd.to_datetime(df[time_col])
    else:
        # Attempt to parse anyway
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    if df[time_col].isna().any():
        raise ValueError("Some dates could not be parsed. Check your time column.")
    return df


def validate_schema(
    df: pd.DataFrame,
    time_col: str = "date",
    target_col: str = "sales",
    optional_cols: Optional[Iterable[str]] = None,
) -> None:
    """Lightweight validation of DataFrame schema."""
    optional_cols = optional_cols or []
    
    # Check required columns exist
    if time_col not in df.columns:
        raise ValueError(f"Time column '{time_col}' not found in DataFrame")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    # Validate time column
    try:
        pd.to_datetime(df[time_col])
    except Exception as e:
        raise ValueError(f"Time column '{time_col}' cannot be parsed as datetime: {e}")
    
    # Validate target column
    try:
        numeric_series = pd.to_numeric(df[target_col], errors="coerce")
        if numeric_series.isna().any():
            raise ValueError(f"Target column '{target_col}' contains non-numeric values")
    except Exception as e:
        raise ValueError(f"Target column '{target_col}' validation failed: {e}")
    
    # Check optional columns exist if specified
    for col in optional_cols:
        if col not in df.columns:
            raise ValueError(f"Optional column '{col}' not found in DataFrame")


@dataclass
class SyntheticConfig:
    num_stores: int = 5
    start_date: str = "2022-01-01"
    end_date: str = "2024-12-31"
    freq: str = "D"  # D, W, M
    seed: Optional[int] = 42


def generate_synthetic_sales(cfg: SyntheticConfig) -> pd.DataFrame:
    """Generate a synthetic sales dataset with seasonality, trend, and promotions.

    Columns: date, store_id, sales, price, promo
    """
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(start=cfg.start_date, end=cfg.end_date, freq=cfg.freq)
    num_days = len(dates)

    frames: List[pd.DataFrame] = []
    for store_id in range(1, cfg.num_stores + 1):
        base_level = rng.uniform(50, 200)
        trend = rng.uniform(0.01, 0.2)  # per period
        seasonal_amp = rng.uniform(5, 30)
        noise_sd = rng.uniform(3, 15)

        t = np.arange(num_days)
        seasonal = seasonal_amp * np.sin(2 * np.pi * t / 7.0)  # weekly seasonality

        promo = (rng.random(num_days) < 0.1).astype(int)
        price = rng.normal(10.0, 1.0, size=num_days) * (1 - 0.1 * promo)

        sales = (
            base_level
            + trend * t
            + seasonal
            + 8.0 * promo  # uplift when promo active
            - 0.7 * (price - 10.0)  # price elasticity
            + rng.normal(0.0, noise_sd, size=num_days)
        )
        sales = np.maximum(0.0, sales)

        df_store = pd.DataFrame(
            {
                "date": dates,
                "store_id": str(store_id),
                "sales": sales.astype(float),
                "price": price.astype(float),
                "promo": promo.astype(int),
            }
        )
        frames.append(df_store)

    df = pd.concat(frames, ignore_index=True)
    return df


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)



