"""
precedent_transactions.py — Precedent Transaction Analysis
Financial Modelling Tool | Grace Matthews

Loads a manually maintained JSON transaction database, filters by sector/year/
deal type, computes multiple statistics, and derives implied valuation for a target.

The transaction database lives at data/transactions.json — add rows there to
expand coverage. Each record should have: ev_usd_m, revenue_usd_m, ebitda_usd_m,
ev_revenue, ev_ebitda, sector, deal_type, year.

Usage:
    from precedent_transactions import PrecedentTransactions
    pt = PrecedentTransactions()
    pt.filter(sector="Enterprise Software", year_start=2020)
    pt.print_table()
    pt.implied_valuation("Target Co", target_revenue=500e6, target_ebitda=120e6)
"""

import json
import os
import numpy as np
import pandas as pd
from tabulate import tabulate


# ── Formatting helpers ────────────────────────────────────────────────────────

def _m(v):
    return f"${v/1e6:,.0f}M" if v is not None and not np.isnan(v) else "N/A"

def _mm(v):
    """Value already in $M."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"${v:,.0f}M"

def _x(v):
    return f"{v:.1f}x" if v is not None and not np.isnan(v) else "N/A"

def _pct(v):
    return f"{v*100:.1f}%" if v is not None and not np.isnan(v) else "N/A"


# ── Data path ────────────────────────────────────────────────────────────────

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "data", "transactions.json")


# ── Engine ────────────────────────────────────────────────────────────────────

class PrecedentTransactions:
    """
    Precedent transaction analysis.

    Parameters
    ----------
    db_path : Path to transactions JSON file. Defaults to data/transactions.json.
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or _DEFAULT_DB
        self._raw    = self._load()
        self._active = self._raw.copy()    # currently filtered view

    # ── Load ─────────────────────────────────────────────────────────────────

    def _load(self) -> pd.DataFrame:
        """Load and normalise the transactions JSON."""
        with open(self.db_path, "r") as f:
            data = json.load(f)
        df = pd.DataFrame(data)

        # Recompute multiples from raw values where pre-calculated fields are missing
        def _safe_div(a_col, b_col):
            return df.apply(
                lambda r: r[a_col] / r[b_col]
                if (pd.notna(r.get(a_col)) and pd.notna(r.get(b_col)) and r[b_col] > 0)
                else r.get(a_col + "_override", np.nan),
                axis=1
            )

        if "ev_revenue" not in df.columns:
            df["ev_revenue"] = np.nan
        if "ev_ebitda" not in df.columns:
            df["ev_ebitda"] = np.nan

        # Fill missing multiples from raw EV / revenue / EBITDA
        mask_rev = df["ev_revenue"].isna() & df["ev_usd_m"].notna() & df["revenue_usd_m"].notna()
        df.loc[mask_rev, "ev_revenue"] = df.loc[mask_rev, "ev_usd_m"] / df.loc[mask_rev, "revenue_usd_m"]

        mask_ebitda = df["ev_ebitda"].isna() & df["ev_usd_m"].notna() & df["ebitda_usd_m"].notna()
        df.loc[mask_ebitda, "ev_ebitda"] = df.loc[mask_ebitda, "ev_usd_m"] / df.loc[mask_ebitda, "ebitda_usd_m"]

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df

    # ── Filter ────────────────────────────────────────────────────────────────

    def filter(
        self,
        sector:     str  = None,
        year_start: int  = None,
        year_end:   int  = None,
        deal_type:  str  = None,
        reset:      bool = True,
    ) -> "PrecedentTransactions":
        """
        Filter the active transaction set. Filters are additive.

        Parameters
        ----------
        sector     : Exact sector string, or partial match (case-insensitive)
        year_start : Earliest year to include (inclusive)
        year_end   : Latest year to include (inclusive)
        deal_type  : "Strategic" or "Financial Sponsor"
        reset      : If True, start from the full database before filtering
        """
        df = self._raw.copy() if reset else self._active.copy()

        if sector:
            df = df[df["sector"].str.contains(sector, case=False, na=False)]
        if year_start:
            df = df[df["year"] >= year_start]
        if year_end:
            df = df[df["year"] <= year_end]
        if deal_type:
            df = df[df["deal_type"].str.lower() == deal_type.lower()]

        self._active = df
        return self    # chainable

    def reset_filters(self) -> "PrecedentTransactions":
        """Revert to the full transaction database."""
        self._active = self._raw.copy()
        return self

    # ── Stats ─────────────────────────────────────────────────────────────────

    def _stats(self, col: str, df: pd.DataFrame = None) -> dict:
        """Return summary stats for a multiple column."""
        df = df if df is not None else self._active
        series = df[col].dropna()
        if series.empty:
            return {k: np.nan for k in ["mean", "median", "p25", "p75", "min", "max", "n"]}
        return {
            "mean":   series.mean(),
            "median": series.median(),
            "p25":    series.quantile(0.25),
            "p75":    series.quantile(0.75),
            "min":    series.min(),
            "max":    series.max(),
            "n":      int(series.count()),
        }

    # ── Display ───────────────────────────────────────────────────────────────

    def print_table(self):
        """Print the filtered transaction set."""
        df = self._active
        if df.empty:
            print("No transactions match the current filters.")
            return

        rows = []
        for _, r in df.sort_values("year").iterrows():
            rows.append([
                str(r.get("year", "")),
                str(r.get("target", ""))[:30],
                str(r.get("acquirer", ""))[:22],
                str(r.get("sector", ""))[:24],
                r.get("deal_type", "")[:10],
                _mm(r.get("ev_usd_m")),
                _mm(r.get("revenue_usd_m")),
                _mm(r.get("ebitda_usd_m")),
                _x(r.get("ev_revenue")),
                _x(r.get("ev_ebitda")),
            ])

        headers = ["Year", "Target", "Acquirer", "Sector", "Type",
                   "EV ($M)", "Revenue", "EBITDA", "EV/Rev", "EV/EBITDA"]

        print("\n" + "═" * 130)
        print(f"  PRECEDENT TRANSACTIONS  ({len(df)} transactions)")
        print("═" * 130)
        print(tabulate(rows, headers=headers, tablefmt="simple", stralign="right"))

        # Summary stats
        rev_s  = self._stats("ev_revenue")
        ebd_s  = self._stats("ev_ebitda")
        print("\n" + "─" * 130)
        for label, key in [("Mean", "mean"), ("Median", "median"),
                            ("25th Pct", "p25"), ("75th Pct", "p75")]:
            print(
                f"  {label:<10}"
                f"{'':>86}"
                f"{_x(rev_s[key]):>8}"
                f"{_x(ebd_s[key]):>12}"
            )
        print(f"\n  n (EV/Rev): {rev_s['n']}    n (EV/EBITDA): {ebd_s['n']}")
        print("═" * 130)

    # ── Implied valuation ─────────────────────────────────────────────────────

    def implied_valuation(
        self,
        target_name:    str,
        target_revenue: float = None,
        target_ebitda:  float = None,
        net_debt:       float = 0.0,
    ) -> pd.DataFrame:
        """
        Apply 25th / median / 75th percentile multiples to the target.

        Parameters
        ----------
        target_name    : Label for the target company
        target_revenue : LTM revenue ($)
        target_ebitda  : LTM EBITDA ($)
        net_debt       : Net debt ($) — converts EV to equity value
        """
        rows = []

        def add_row(multiple_col, metric_val, label):
            if metric_val is None:
                return
            s = self._stats(multiple_col)
            if np.isnan(s["p25"]):
                return
            for stat_lbl, key in [("25th Pct", "p25"), ("Median", "median"), ("75th Pct", "p75")]:
                impl_ev = s[key] * metric_val
                impl_eq = impl_ev - net_debt
                rows.append({
                    "Basis":       label,
                    "Statistic":   stat_lbl,
                    "Multiple":    _x(s[key]),
                    "Metric":      _mm(metric_val / 1e6),
                    "Impl. EV":    _mm(impl_ev / 1e6),
                    "Impl. Equity": _mm(impl_eq / 1e6),
                })

        add_row("ev_revenue", target_revenue, "EV / Revenue")
        add_row("ev_ebitda",  target_ebitda,  "EV / EBITDA")

        if not rows:
            print("No sufficient data to compute implied valuation.")
            return pd.DataFrame()

        result = pd.DataFrame(rows)

        print("\n" + "═" * 80)
        print(f"  IMPLIED VALUATION — {target_name.upper()}")
        if net_debt:
            print(f"  Net Debt: {_m(net_debt)}")
        print(f"  Based on {len(self._active)} transactions")
        print("═" * 80)
        print(tabulate(result, headers="keys", tablefmt="simple",
                       showindex=False, stralign="right"))
        print("═" * 80 + "\n")
        return result

    # ── Available sectors / years ─────────────────────────────────────────────

    @property
    def sectors(self) -> list:
        """List of unique sectors in the full database."""
        return sorted(self._raw["sector"].dropna().unique().tolist())

    @property
    def years(self) -> list:
        """List of unique years in the full database."""
        return sorted(self._raw["year"].dropna().unique().tolist())

    @property
    def deal_types(self) -> list:
        return sorted(self._raw["deal_type"].dropna().unique().tolist())
