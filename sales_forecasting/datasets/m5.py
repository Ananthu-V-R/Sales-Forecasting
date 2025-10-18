from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def prepare_m5(
    raw_dir: str | Path,
    output_csv: str | Path,
    level: str = "store",  # or "item"
) -> Path:
    """Prepare a tidy M5 dataset at daily frequency.

    Inputs expected in raw_dir (as downloaded from Kaggle M5):
    - calendar.csv
    - sales_train_validation.csv (or sales_train_evaluation.csv)
    - sell_prices.csv

    Output columns (store level): date, store_id, sales
    Output columns (item level): date, store_id, item_id, sales, price (where available)
    """
    raw_dir = Path(raw_dir)
    calendar_path = raw_dir / "calendar.csv"
    sales_path = raw_dir / "sales_train_validation.csv"
    if not sales_path.exists():
        # fallback if only evaluation file is present
        sales_path = raw_dir / "sales_train_evaluation.csv"
    prices_path = raw_dir / "sell_prices.csv"

    if not (calendar_path.exists() and sales_path.exists() and prices_path.exists()):
        missing = [p.name for p in [calendar_path, sales_path, prices_path] if not p.exists()]
        raise FileNotFoundError(f"Missing M5 files in {raw_dir}: {missing}")

    calendar = pd.read_csv(calendar_path)
    # Map d_1..d_1913 -> date
    date_map = calendar.set_index("d")["date"].to_dict()

    sales = pd.read_csv(sales_path)
    id_cols = [c for c in sales.columns if not c.startswith("d_")]
    day_cols = [c for c in sales.columns if c.startswith("d_")]

    # Melt to long
    sales_long = sales.melt(
        id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="sales"
    )
    sales_long["date"] = pd.to_datetime(sales_long["d"].map(date_map))
    # Extract store and item
    sales_long["store_id"] = sales_long["store_id"].astype(str)
    sales_long["item_id"] = sales_long["item_id"].astype(str)

    if level == "store":
        tidy = (
            sales_long.groupby(["date", "store_id"], as_index=False)["sales"].sum()
        )
    else:
        tidy = sales_long[["date", "store_id", "item_id", "sales"]].copy()
        # join price if available for same week and store/item
        prices = pd.read_csv(prices_path)
        # prices has weekly level by wm_yr_wk; map dates to wm_yr_wk via calendar
        cal_prices = calendar[["date", "wm_yr_wk"]].copy()
        cal_prices["date"] = pd.to_datetime(cal_prices["date"])
        tidy = tidy.merge(cal_prices, on="date", how="left")
        tidy = tidy.merge(
            prices.rename(columns={"store_id": "store_id", "item_id": "item_id"}),
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left",
        )
        tidy = tidy.rename(columns={"sell_price": "price"})
        tidy.drop(columns=["wm_yr_wk"], inplace=True)

    tidy = tidy.sort_values(["store_id", "date"]).reset_index(drop=True)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(out, index=False)
    return out


def kaggle_download_m5(dest: str | Path) -> None:
    """Download M5 dataset via Kaggle API if credentials are configured.

    Requires `kaggle` package and ~/.kaggle/kaggle.json credentials.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    # This dataset is split; we fetch files explicitly
    api.dataset_download_file(
        "m5-forecasting-accuracy", "calendar.csv", path=str(dest), force=False
    )
    api.dataset_download_file(
        "m5-forecasting-accuracy", "sell_prices.csv", path=str(dest), force=False
    )
    api.dataset_download_file(
        "m5-forecasting-accuracy", "sales_train_validation.csv", path=str(dest), force=False
    )
    # unzip any downloaded .zip files
    for z in dest.glob("*.zip"):
        import zipfile

        with zipfile.ZipFile(z, "r") as zip_ref:
            zip_ref.extractall(dest)
        z.unlink()


