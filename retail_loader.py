from pathlib import Path
import io
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_datetime64_any_dtype
from IPython.display import display, Markdown


class RetailLoader:
    """Load, preview, clean, merge, and quickly describe retail datasets."""
    NAMES = ("transactions", "products", "stores", "discounts", "customers")

    def __init__(self, data_dir: str | Path = "Data"):
        self.data_dir = Path(data_dir)
        self.frames: dict[str, pd.DataFrame] = {}
        self.merged: pd.DataFrame | None = None

    # ---------- Load ----------
    def load(self) -> dict[str, pd.DataFrame]:
        files = {
            "transactions": "transactions.csv",
            "products":     "products.csv",
            "stores":       "stores.csv",
            "discounts":    "discounts.csv",
            "customers":    "customers.csv",
        }
        for k, fname in files.items():
            df = pd.read_csv(self.data_dir / fname, low_memory=False)
            self.frames[k] = df
            print(f"{k.capitalize()} Data Loaded Successfully")
        return self.frames

    # ---------- Preview (First & Last n rows) ----------
    @staticmethod
    def _concat_head_tail(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
        return pd.concat([df.head(n).copy(), df.tail(n).copy()], axis=0)

    @staticmethod
    def _show_preview(title: str, df: pd.DataFrame) -> None:
        display(Markdown(f"### {title}"))
        display(df)

    def preview(self, n: int = 5) -> None:
        order = getattr(self, "NAMES", tuple(self.frames.keys()))
        for name in order:
            if name not in self.frames:
                continue
            merged = self._concat_head_tail(self.frames[name], n=n)
            self._show_preview(f"**{name.title()} Dataset (First & Last {n} Rows)**", merged)

    # ---------- Step 3: Dtypes ----------
    def check_dtypes(self) -> None:
        for name, df in self.frames.items():
            print(f"\n=== {name.upper()} Data Types ===")
            print(df.dtypes)
            print("-" * 50)

    # ---------- Step 4: Missing Values ----------
    def check_missing(self) -> None:
        for name, df in self.frames.items():
            print(f"\n=== {name.upper()} Missing Values ===")
            print(df.isnull().sum())
            print("-" * 50)

    # ---------- Step 5: Duplicate Check / Drop ----------
    def check_duplicates(self) -> None:
        for name, df in self.frames.items():
            print(f"{name.title()} → {df.duplicated().sum()} duplicate rows")
        print("-" * 50)

    def drop_duplicates(self, subset: dict | None = None, keep: str = "first", report: bool = True) -> dict:
        summary = {}
        for name, df in self.frames.items():
            before = len(df)
            cols = None
            if isinstance(subset, dict) and name in subset:
                cols = subset[name]  # list or None
            self.frames[name] = df.drop_duplicates(subset=cols, keep=keep).reset_index(drop=True)
            after = len(self.frames[name])
            summary[name] = {"before": before, "after": after, "dropped": before - after}
        if report:
            print("\n=== Duplicates Removal Summary ===")
            for k, v in summary.items():
                print(f"{k.title():<14} before={v['before']:<6} after={v['after']:<6} dropped={v['dropped']}")
            print("-" * 50)
        return summary

    # ---------- Step 6: Fill Missing ----------
    def fill_missing(
        self,
        numeric_strategy: str = "median",     # "median" | "mean" | "zero"
        categorical_strategy: str = "mode",   # "mode"   | "constant"
        categorical_constant: str = "Unknown",
        datetime_strategy: str = "ffill",     # "ffill"  | "mode" | "constant"
        datetime_constant: pd.Timestamp | None = None,
        per_dataset_overrides: dict | None = None,
        report: bool = True
    ) -> dict:

        def _num_fill(s: pd.Series, strategy: str):
            if strategy == "median": return s.fillna(s.median())
            if strategy == "mean":   return s.fillna(s.mean())
            if strategy == "zero":   return s.fillna(0)
            return s

        def _cat_fill(s: pd.Series, strategy: str, constant: str):
            if strategy == "mode":
                m = s.mode(dropna=True)
                val = m.iloc[0] if not m.empty else constant
                return s.fillna(val)
            if strategy == "constant": return s.fillna(constant)
            return s

        def _dt_fill(s: pd.Series, strategy: str, constant):
            if strategy == "ffill":     return s.fillna(method="ffill")
            if strategy == "mode":
                m = s.mode(dropna=True)
                val = m.iloc[0] if not m.empty else constant
                return s.fillna(val)
            if strategy == "constant":  return s.fillna(constant)
            return s

        changes = {}
        for name, df in self.frames.items():
            ovr = (per_dataset_overrides or {}).get(name, {})
            num_map = ovr.get("numeric", {})
            cat_map = ovr.get("categorical", {})
            dt_map  = ovr.get("datetime", {})
            cat_const = ovr.get("categorical_constant", categorical_constant)
            dt_const  = ovr.get("datetime_constant", datetime_constant)

            work = df.copy()

            # best-effort: parse datetime-like columns by name
            for col in work.columns:
                if is_datetime64_any_dtype(work[col]):
                    continue
                if any(tok in col.lower() for tok in ("date", "dt", "timestamp", "time")):
                    try:
                        work[col] = pd.to_datetime(work[col], errors="ignore")
                    except Exception:
                        pass

            filled_cols = {}
            for col in work.columns:
                na_before = work[col].isna().sum()
                if na_before == 0:
                    continue
                if is_numeric_dtype(work[col]):
                    strat = num_map.get(col, numeric_strategy)
                    work[col] = _num_fill(work[col], strat)
                elif is_datetime64_any_dtype(work[col]):
                    strat = dt_map.get(col, datetime_strategy)
                    work[col] = _dt_fill(work[col], strat, dt_const)
                else:
                    strat = cat_map.get(col, categorical_strategy)
                    work[col] = _cat_fill(work[col], strat, cat_const)
                na_after = work[col].isna().sum()
                if na_before - na_after > 0:
                    filled_cols[col] = int(na_before - na_after)

            self.frames[name] = work
            changes[name] = filled_cols

        if report:
            print("\n=== Missing Value Imputation Summary ===")
            for name, cols in changes.items():
                if not cols:
                    print(f"{name.title():<14} no fills applied")
                else:
                    total = sum(cols.values())
                    details = ", ".join([f"{c}:{n}" for c, n in cols.items()])
                    print(f"{name.title():<14} filled {total} → {details}")
            print("-" * 50)
        return changes

    # ---------- Step 7: Info / Shape ----------
    def print_info(self) -> None:
        """Print pandas .info() (with deep memory) for each dataset."""
        print("\n=== Dataset Info ===")
        for name, df in self.frames.items():
            buf = io.StringIO()
            df.info(buf=buf, memory_usage="deep")
            print(f"\n--- {name.upper()} ---")
            print(buf.getvalue().strip())
        print("-" * 50)

    def check_shape(self) -> None:
        """Print rows × columns for each dataset."""
        print("\n=== Dataset Shape (rows, cols) ===")
        for name, df in self.frames.items():
            print(f"{name.title():<12} {df.shape}")
        print("-" * 50)

    # ---------- Step 8 (Short): Describe ----------
    def describe_short(self, round_to: int = 3) -> None:
        """Quick stats: numeric .describe() and categorical .describe() only."""
        for name, df in self.frames.items():
            display(Markdown(f"## {name.title()} - Quick Describe"))  # Markdown avoids mojibake

            num = df.select_dtypes(include=[np.number])
            if not num.empty:
                print("\n[Numeric]")
                print(num.describe().T.round(round_to))  # count, mean, std, min, 50%, max

            cat = df.select_dtypes(include=["object", "category"])
            if not cat.empty:
                print("\n[Categorical]")
                # shows: count, unique, top, freq
                print(cat.describe().T)
        print("-" * 50)

    # ---------- Merge (no saving) ----------
    def merge_quick(self, how: str = "left") -> pd.DataFrame:
        """
        Simple merge using exact keys:
        Product ID, Store ID, (Category, Sub Category).
        Adds In_Discount_Period flag. No saving.
        """
        t = self.frames["transactions"]
        p = self.frames["products"]
        s = self.frames["stores"]
        d = self.frames["discounts"]

        m = (
            t.merge(p, on="Product ID", how=how)
             .merge(s, on="Store ID",   how=how)
             .merge(d, on=["Category", "Sub Category"], how=how)
        )

        # safe datetime
        for col in ["Date", "Start", "End"]:
            if col in m.columns:
                m[col] = pd.to_datetime(m[col], errors="coerce")

        # flag
        if {"Date", "Start", "End"}.issubset(m.columns):
            m["In_Discount_Period"] = (m["Date"] >= m["Start"]) & (m["Date"] <= m["End"])
        else:
            m["In_Discount_Period"] = False

        self.merged = m
        return m

    def filter_basic(self) -> pd.DataFrame:
        """
        Keep positive Quantity & Line Total, and only a few columns.
        """
        if self.merged is None:
            raise ValueError("Run merge_quick() first.")
        df = self.merged.copy()

        # Coerce numerics, then filter
        q = pd.to_numeric(df["Quantity"], errors="coerce")
        lt = pd.to_numeric(df["Line Total"], errors="coerce")

        mask = (q > 0) & (lt > 0)
        keep_cols = [c for c in ["Quantity", "Line Total", "In_Discount_Period"] if c in df.columns]
        filtered = df.loc[mask, keep_cols].dropna()
        return filtered

    def info_preview(self, n: int = 5, capture: bool = False):
        """
        Print DataFrame.info() and show head(n).
        If capture=True, return (info_text, head_df) instead of printing.
        """
        if self.merged is None:
            raise ValueError("Run merge_quick() first.")

        if capture:
            buf = io.StringIO()
            self.merged.info(buf=buf)
            info_text = buf.getvalue()
            head_df = self.merged.head(n)
            return info_text, head_df

        print("=== MERGED INFO ===")
        self.merged.info()
        print(f"\n=== MERGED PREVIEW (top {n}) ===")
        display(self.merged.head(n))
