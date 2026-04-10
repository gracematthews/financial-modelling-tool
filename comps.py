"""
comps.py — Comparable Company Analysis
Financial Modelling Tool | Grace Matthews

Fetches live financials for a set of public comparables,
calculates trading multiples, and derives implied valuation
for a target company.

Usage:
    from comps import CompsAnalysis
    comps = CompsAnalysis(tickers=["MSFT", "GOOGL", "META"])
    comps.run(target_name="Acme Corp", target_revenue=500e6, target_ebitda=120e6)
"""

import yfinance as yf
import pandas as pd
import numpy as np
from tabulate import tabulate
from datetime import datetime
import warnings
import os

warnings.filterwarnings("ignore")


# ── Formatting helpers ────────────────────────────────────────────────────────

def fmt_millions(val):
    """Format a dollar value in millions with $M suffix."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"${val / 1e6:,.0f}M"

def fmt_billions(val):
    """Format a dollar value in billions with $B suffix."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"${val / 1e9:.1f}B"

def fmt_multiple(val, suffix="x"):
    """Format a multiple with one decimal place."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.1f}{suffix}"

def fmt_pct(val):
    """Format a percentage."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val * 100:.1f}%"


# ── Data fetching ─────────────────────────────────────────────────────────────

def fetch_company_data(ticker: str) -> dict:
    """
    Pull key financial metrics for a single public company.
    Returns a dict of raw values (in dollars).
    """
    try:
        t = yf.Ticker(ticker)
        info = t.info
        fin = t.financials          # annual income statement (cols = most recent first)
        bs  = t.balance_sheet       # annual balance sheet

        # Market cap and share price
        market_cap = info.get("marketCap")
        price      = info.get("currentPrice") or info.get("regularMarketPrice")
        shares     = info.get("sharesOutstanding")

        # Enterprise value components
        total_debt = info.get("totalDebt", 0) or 0
        cash       = info.get("totalCash", 0) or 0
        ev         = (market_cap or 0) + total_debt - cash

        # Income statement — pull LTM (most recent annual column)
        def get_fin(label):
            """Safely retrieve a row from the income statement."""
            try:
                row = fin.loc[fin.index.str.contains(label, case=False, na=False)]
                if not row.empty:
                    val = row.iloc[0, 0]   # most recent annual
                    return float(val) if pd.notna(val) else None
            except Exception:
                pass
            return None

        revenue    = get_fin("Total Revenue")
        ebit       = get_fin("EBIT")
        net_income = get_fin("Net Income")

        # EBITDA: prefer info field, fall back to EBIT + D&A
        ebitda = info.get("ebitda")
        if not ebitda:
            da = get_fin("Depreciation")
            if ebit and da:
                ebitda = ebit + da

        # Gross profit margin
        gross_profit = get_fin("Gross Profit")
        gp_margin = (gross_profit / revenue) if (gross_profit and revenue) else None

        # EPS (diluted)
        eps = info.get("trailingEps")

        # Multiples
        ev_rev    = (ev / revenue)    if (ev and revenue and revenue > 0) else None
        ev_ebitda = (ev / ebitda)     if (ev and ebitda and ebitda > 0)  else None
        ev_ebit   = (ev / ebit)       if (ev and ebit   and ebit   > 0)  else None
        pe        = (price / eps)     if (price and eps  and eps    > 0)  else None

        return {
            "ticker":      ticker.upper(),
            "name":        info.get("shortName", ticker),
            "market_cap":  market_cap,
            "ev":          ev,
            "revenue":     revenue,
            "ebitda":      ebitda,
            "ebit":        ebit,
            "net_income":  net_income,
            "gp_margin":   gp_margin,
            "ev_rev":      ev_rev,
            "ev_ebitda":   ev_ebitda,
            "ev_ebit":     ev_ebit,
            "pe":          pe,
            "error":       None,
        }

    except Exception as e:
        return {"ticker": ticker.upper(), "name": ticker, "error": str(e)}


# ── Core analysis class ───────────────────────────────────────────────────────

class CompsAnalysis:
    """
    Comparable company analysis.

    Parameters
    ----------
    tickers : list[str]
        Public company tickers to use as comparables.
    """

    def __init__(self, tickers: list):
        self.tickers = [t.upper() for t in tickers]
        self.data    = []          # raw dicts from fetch_company_data
        self.df      = None        # cleaned DataFrame of comps
        self._fetched = False

    # ── Fetch ────────────────────────────────────────────────────────────────

    def fetch(self):
        """Fetch financial data for all tickers."""
        print(f"Fetching data for {len(self.tickers)} comparables...\n")
        results = []
        for ticker in self.tickers:
            print(f"  {ticker}...", end=" ")
            d = fetch_company_data(ticker)
            if d["error"]:
                print(f"ERROR — {d['error']}")
            else:
                print(f"OK  ({d['name']})")
            results.append(d)

        self.data = [d for d in results if not d["error"]]
        if not self.data:
            raise ValueError("No valid comparable data fetched.")

        self.df = pd.DataFrame(self.data)
        self._fetched = True
        print(f"\n{len(self.data)}/{len(self.tickers)} companies loaded successfully.")

    # ── Stats ────────────────────────────────────────────────────────────────

    def _stats(self, col: str) -> dict:
        """Return summary stats for a multiple column (NaN-safe)."""
        series = self.df[col].dropna()
        if series.empty:
            return {k: np.nan for k in ["mean", "median", "p25", "p75", "min", "max"]}
        return {
            "mean":   series.mean(),
            "median": series.median(),
            "p25":    series.quantile(0.25),
            "p75":    series.quantile(0.75),
            "min":    series.min(),
            "max":    series.max(),
        }

    # ── Display ──────────────────────────────────────────────────────────────

    def print_comps_table(self):
        """Print the comps table to stdout."""
        if not self._fetched:
            self.fetch()

        rows = []
        for _, r in self.df.iterrows():
            rows.append([
                r["ticker"],
                r["name"][:28],
                fmt_billions(r.get("market_cap")),
                fmt_billions(r.get("ev")),
                fmt_millions(r.get("revenue")),
                fmt_millions(r.get("ebitda")),
                fmt_pct(r.get("gp_margin")),
                fmt_multiple(r.get("ev_rev")),
                fmt_multiple(r.get("ev_ebitda")),
                fmt_multiple(r.get("ev_ebit")),
                fmt_multiple(r.get("pe")),
            ])

        headers = [
            "Ticker", "Name",
            "Mkt Cap", "EV",
            "Revenue", "EBITDA", "GP Mgn",
            "EV/Rev", "EV/EBITDA", "EV/EBIT", "P/E"
        ]

        print("\n" + "═" * 110)
        print("  COMPARABLE COMPANY ANALYSIS")
        print("═" * 110)
        print(tabulate(rows, headers=headers, tablefmt="simple", stralign="right"))

        # Summary stats
        print("\n" + "─" * 110)
        for label, fn in [("Mean", "mean"), ("Median", "median"),
                          ("25th Pct", "p25"), ("75th Pct", "p75")]:
            ev_rev_s    = self._stats("ev_rev")
            ev_ebitda_s = self._stats("ev_ebitda")
            ev_ebit_s   = self._stats("ev_ebit")
            pe_s        = self._stats("pe")
            print(
                f"  {label:<10}"
                f"{'':>47}"   # spacer to align with multiple columns
                f"{fmt_multiple(ev_rev_s[fn]):>8}"
                f"{fmt_multiple(ev_ebitda_s[fn]):>11}"
                f"{fmt_multiple(ev_ebit_s[fn]):>9}"
                f"{fmt_multiple(pe_s[fn]):>8}"
            )
        print("═" * 110)

    # ── Implied valuation ────────────────────────────────────────────────────

    def implied_valuation(
        self,
        target_name:    str,
        target_revenue: float = None,
        target_ebitda:  float = None,
        target_ebit:    float = None,
        target_net_income: float = None,
        net_debt:       float = 0.0,
    ) -> pd.DataFrame:
        """
        Apply comps multiples (25th–75th percentile range) to target metrics
        to produce an implied EV and equity value range.

        Parameters
        ----------
        target_name     : Company name label
        target_revenue  : LTM revenue ($)
        target_ebitda   : LTM EBITDA ($)
        target_ebit     : LTM EBIT ($)
        target_net_income : LTM net income ($)  — used for P/E equity value
        net_debt        : Total debt minus cash ($) — converts EV → equity value
        """
        if not self._fetched:
            self.fetch()

        rows = []

        def ev_range(multiple_col, metric_val, metric_label):
            """Calculate implied EV range from a multiple band."""
            if metric_val is None:
                return None
            s = self._stats(multiple_col)
            if np.isnan(s["p25"]):
                return None
            low_ev  = s["p25"]    * metric_val
            mid_ev  = s["median"] * metric_val
            high_ev = s["p75"]    * metric_val
            low_eq  = low_ev  - net_debt
            mid_eq  = mid_ev  - net_debt
            high_eq = high_ev - net_debt
            return {
                "Basis":          metric_label,
                "Metric":         fmt_millions(metric_val),
                "Multiple Low":   fmt_multiple(s["p25"]),
                "Multiple Mid":   fmt_multiple(s["median"]),
                "Multiple High":  fmt_multiple(s["p75"]),
                "Impl. EV Low":   fmt_millions(low_ev),
                "Impl. EV Mid":   fmt_millions(mid_ev),
                "Impl. EV High":  fmt_millions(high_ev),
                "Impl. Eq. Low":  fmt_millions(low_eq),
                "Impl. Eq. Mid":  fmt_millions(mid_eq),
                "Impl. Eq. High": fmt_millions(high_eq),
            }

        for col, metric, label in [
            ("ev_rev",    target_revenue,    "EV / Revenue"),
            ("ev_ebitda", target_ebitda,     "EV / EBITDA"),
            ("ev_ebit",   target_ebit,       "EV / EBIT"),
        ]:
            row = ev_range(col, metric, label)
            if row:
                rows.append(row)

        # P/E → equity value directly
        if target_net_income:
            s = self._stats("pe")
            if not np.isnan(s["p25"]):
                rows.append({
                    "Basis":          "P/E (equity)",
                    "Metric":         fmt_millions(target_net_income),
                    "Multiple Low":   fmt_multiple(s["p25"]),
                    "Multiple Mid":   fmt_multiple(s["median"]),
                    "Multiple High":  fmt_multiple(s["p75"]),
                    "Impl. EV Low":   "—",
                    "Impl. EV Mid":   "—",
                    "Impl. EV High":  "—",
                    "Impl. Eq. Low":  fmt_millions(s["p25"]    * target_net_income),
                    "Impl. Eq. Mid":  fmt_millions(s["median"] * target_net_income),
                    "Impl. Eq. High": fmt_millions(s["p75"]    * target_net_income),
                })

        result_df = pd.DataFrame(rows)

        print("\n" + "═" * 110)
        print(f"  IMPLIED VALUATION — {target_name.upper()}")
        if net_debt:
            print(f"  Net Debt: {fmt_millions(net_debt)}")
        print("═" * 110)
        print(tabulate(result_df, headers="keys", tablefmt="simple",
                       showindex=False, stralign="right"))
        print("═" * 110)
        print(f"  Multiples based on 25th / Median / 75th percentile of {len(self.data)} comparables")
        print(f"  Data as of {datetime.today().strftime('%d %b %Y')} via Yahoo Finance")
        print("═" * 110 + "\n")

        return result_df

    # ── Export ───────────────────────────────────────────────────────────────

    def to_excel(
        self,
        target_name:       str   = None,
        target_revenue:    float = None,
        target_ebitda:     float = None,
        target_ebit:       float = None,
        target_net_income: float = None,
        net_debt:          float = 0.0,
        output_dir:        str   = None,
    ) -> str:
        """
        Export comps table and implied valuation to a formatted Excel workbook.
        Returns the file path.
        """
        if not self._fetched:
            self.fetch()

        output_dir = output_dir or os.path.expanduser("~/Documents/financial-modelling/output")
        os.makedirs(output_dir, exist_ok=True)

        date_str  = datetime.today().strftime("%Y-%m-%d")
        safe_name = (target_name or "comps").replace(" ", "_").lower()
        path      = os.path.join(output_dir, f"comps_{safe_name}_{date_str}.xlsx")

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            # Sheet 1: raw comps
            display_cols = {
                "ticker":     "Ticker",
                "name":       "Company",
                "market_cap": "Market Cap ($)",
                "ev":         "Enterprise Value ($)",
                "revenue":    "Revenue ($)",
                "ebitda":     "EBITDA ($)",
                "ebit":       "EBIT ($)",
                "net_income": "Net Income ($)",
                "gp_margin":  "GP Margin",
                "ev_rev":     "EV/Revenue",
                "ev_ebitda":  "EV/EBITDA",
                "ev_ebit":    "EV/EBIT",
                "pe":         "P/E",
            }
            export_df = self.df[[c for c in display_cols if c in self.df.columns]].copy()
            export_df.rename(columns=display_cols, inplace=True)
            export_df.to_excel(writer, sheet_name="Comps", index=False)

            # Sheet 2: implied valuation (if target provided)
            if target_name:
                iv_df = self.implied_valuation(
                    target_name=target_name,
                    target_revenue=target_revenue,
                    target_ebitda=target_ebitda,
                    target_ebit=target_ebit,
                    target_net_income=target_net_income,
                    net_debt=net_debt,
                )
                iv_df.to_excel(writer, sheet_name="Implied Valuation", index=False)

        print(f"Saved to {path}")
        return path

    # ── Convenience entry point ───────────────────────────────────────────────

    def run(
        self,
        target_name:       str   = None,
        target_revenue:    float = None,
        target_ebitda:     float = None,
        target_ebit:       float = None,
        target_net_income: float = None,
        net_debt:          float = 0.0,
        export_excel:      bool  = False,
    ):
        """
        Fetch data, print comps table, and optionally run implied valuation.

        Parameters
        ----------
        target_name        : Name of the company being valued
        target_revenue     : LTM revenue ($)
        target_ebitda      : LTM EBITDA ($)
        target_ebit        : LTM EBIT ($)  — optional, derived if omitted
        target_net_income  : LTM net income ($) — optional
        net_debt           : Net debt ($) — subtracts from EV to get equity value
        export_excel       : If True, also write .xlsx to output/
        """
        self.fetch()
        self.print_comps_table()

        if target_name:
            self.implied_valuation(
                target_name=target_name,
                target_revenue=target_revenue,
                target_ebitda=target_ebitda,
                target_ebit=target_ebit,
                target_net_income=target_net_income,
                net_debt=net_debt,
            )

        if export_excel:
            self.to_excel(
                target_name=target_name,
                target_revenue=target_revenue,
                target_ebitda=target_ebitda,
                target_ebit=target_ebit,
                target_net_income=target_net_income,
                net_debt=net_debt,
            )
