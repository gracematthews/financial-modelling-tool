"""
dcf.py — Discounted Cash Flow Model
Financial Modelling Tool | Grace Matthews

Five-year explicit projection + terminal value (Gordon Growth).
Outputs: implied EV, equity value, price per share, sensitivity table.

Usage:
    from dcf import DCFModel
    model = DCFModel(
        base_revenue    = 500e6,
        growth_rates    = [0.15, 0.12, 0.10, 0.08, 0.07],
        ebitda_margins  = [0.25, 0.27, 0.28, 0.29, 0.30],
        wacc            = 0.10,
        terminal_growth_rate = 0.025,
        net_debt        = 50e6,
        shares_outstanding   = 100e6,
    )
    results = model.compute()
    model.print_results()
"""

import numpy as np
import pandas as pd
from tabulate import tabulate


# ── Formatting helpers ────────────────────────────────────────────────────────

def _m(v):
    """Format as $XM."""
    return f"${v/1e6:,.0f}M" if v is not None and not np.isnan(v) else "N/A"

def _pct(v):
    return f"{v*100:.1f}%" if v is not None and not np.isnan(v) else "N/A"

def _x(v):
    return f"{v:.1f}x" if v is not None and not np.isnan(v) else "N/A"


# ── DCF engine ────────────────────────────────────────────────────────────────

class DCFModel:
    """
    Discounted Cash Flow model.

    Parameters
    ----------
    base_revenue         : LTM / Year 0 revenue ($)
    growth_rates         : Annual revenue growth rates as decimals.
                           Pass a single float to hold constant, or a list.
    ebitda_margins       : Annual EBITDA margins. Single float or list.
    da_pct               : D&A as % of revenue (default 3%)
    capex_pct            : Capex as % of revenue (default 5%)
    nwc_pct              : Change in NWC as % of revenue change (default 10%)
    tax_rate             : Effective tax rate (default 25%)
    wacc                 : Discount rate (default 10%)
    terminal_growth_rate : Perpetuity growth rate for terminal value (default 2.5%)
    net_debt             : Debt minus cash — converts EV to equity value
    shares_outstanding   : For price-per-share output (optional)
    projection_years     : Explicit forecast period (default 5)
    """

    def __init__(
        self,
        base_revenue:          float,
        growth_rates,                      # float or list[float]
        ebitda_margins,                    # float or list[float]
        da_pct:                float = 0.03,
        capex_pct:             float = 0.05,
        nwc_pct:               float = 0.10,
        tax_rate:              float = 0.25,
        wacc:                  float = 0.10,
        terminal_growth_rate:  float = 0.025,
        net_debt:              float = 0.0,
        shares_outstanding:    float = None,
        projection_years:      int   = 5,
    ):
        self.base_revenue = base_revenue
        self.n            = projection_years
        self.da_pct       = da_pct
        self.capex_pct    = capex_pct
        self.nwc_pct      = nwc_pct
        self.tax_rate     = tax_rate
        self.wacc         = wacc
        self.tgr          = terminal_growth_rate
        self.net_debt     = net_debt
        self.shares       = shares_outstanding

        # Extend scalar inputs to full lists
        self.growth_rates    = self._to_list(growth_rates,    projection_years)
        self.ebitda_margins  = self._to_list(ebitda_margins,  projection_years)

        self._results = None

    @staticmethod
    def _to_list(val, n: int) -> list:
        """Convert a scalar or list to a list of length n."""
        if isinstance(val, (int, float)):
            return [val] * n
        lst = list(val)
        return (lst + [lst[-1]] * n)[:n]   # extend with last value if short

    # ── Compute ──────────────────────────────────────────────────────────────

    def compute(self) -> dict:
        """
        Run the DCF and return a results dict containing:
            projections  : DataFrame — year-by-year cash flows
            ev           : Implied enterprise value ($)
            equity_value : Implied equity value ($)
            price_per_share : Implied share price (or None)
            tv_pct       : Terminal value as % of total EV
            sensitivity  : DataFrame — equity value vs WACC × TGR
        """
        if self.wacc <= self.tgr:
            raise ValueError(f"WACC ({self.wacc:.1%}) must exceed terminal growth rate ({self.tgr:.1%})")

        revenues, ebitdas, das, ebits, nopats = [], [], [], [], []
        capexes, nwcs, fcfs, pv_fcfs = [], [], [], []

        prev_rev = self.base_revenue

        for i in range(self.n):
            year = i + 1
            rev    = prev_rev * (1 + self.growth_rates[i])
            ebitda = rev * self.ebitda_margins[i]
            da     = rev * self.da_pct
            ebit   = ebitda - da
            nopat  = ebit * (1 - self.tax_rate)
            capex  = rev * self.capex_pct
            d_nwc  = (rev - prev_rev) * self.nwc_pct
            fcf    = nopat + da - capex - d_nwc
            pv     = fcf / (1 + self.wacc) ** year

            revenues.append(rev);   ebitdas.append(ebitda)
            das.append(da);         ebits.append(ebit)
            nopats.append(nopat);   capexes.append(capex)
            nwcs.append(d_nwc);     fcfs.append(fcf)
            pv_fcfs.append(pv)
            prev_rev = rev

        # Terminal value — Gordon Growth on Year N FCF
        tv      = (fcfs[-1] * (1 + self.tgr)) / (self.wacc - self.tgr)
        pv_tv   = tv / (1 + self.wacc) ** self.n
        pv_sum  = sum(pv_fcfs)
        ev      = pv_sum + pv_tv
        eq      = ev - self.net_debt
        pps     = eq / self.shares if self.shares else None
        tv_pct  = pv_tv / ev

        # Build projection DataFrame
        projections = pd.DataFrame({
            "Year":           list(range(1, self.n + 1)),
            "Revenue ($M)":   [r / 1e6 for r in revenues],
            "Growth":         self.growth_rates,
            "EBITDA ($M)":    [e / 1e6 for e in ebitdas],
            "EBITDA Margin":  [e / r   for e, r in zip(ebitdas, revenues)],
            "D&A ($M)":       [d / 1e6 for d in das],
            "EBIT ($M)":      [e / 1e6 for e in ebits],
            "NOPAT ($M)":     [n / 1e6 for n in nopats],
            "Capex ($M)":     [c / 1e6 for c in capexes],
            "ΔNWC ($M)":      [n / 1e6 for n in nwcs],
            "FCF ($M)":       [f / 1e6 for f in fcfs],
            "PV of FCF ($M)": [p / 1e6 for p in pv_fcfs],
        })

        # Sensitivity: equity value (or $/share) across WACC × TGR
        wacc_range = np.arange(self.wacc - 0.020, self.wacc + 0.025, 0.005)
        tgr_range  = np.arange(self.tgr  - 0.010, self.tgr  + 0.013, 0.0025)

        def _ev_for(w, g):
            """Recompute EV for given WACC and terminal growth rate."""
            if w <= g:
                return np.nan
            # Re-discount the same FCF stream at different WACC
            pv_f = sum(fcfs[i] / (1 + w) ** (i + 1) for i in range(self.n))
            tv_s = (fcfs[-1] * (1 + g)) / (w - g)
            return pv_f + tv_s / (1 + w) ** self.n

        sens = {}
        for g in tgr_range:
            col = []
            for w in wacc_range:
                ev_s = _ev_for(w, g)
                eq_s = ev_s - self.net_debt if not np.isnan(ev_s) else np.nan
                col.append(eq_s / self.shares if self.shares else eq_s)
            sens[f"{g*100:.2f}%"] = col

        sensitivity = pd.DataFrame(
            sens,
            index=[f"{w*100:.1f}%" for w in wacc_range],
        )
        sensitivity.index.name = "WACC \\ TGR →"

        self._results = {
            "projections":   projections,
            "ev":            ev,
            "pv_fcfs":       pv_sum,
            "pv_terminal":   pv_tv,
            "terminal_value": tv,
            "tv_pct":        tv_pct,
            "equity_value":  eq,
            "price_per_share": pps,
            "sensitivity":   sensitivity,
            "fcfs":          fcfs,      # raw list, for charts
            "pv_fcfs_list":  pv_fcfs,
        }
        return self._results

    # ── Print ─────────────────────────────────────────────────────────────────

    def print_results(self):
        """Pretty-print results to stdout."""
        if self._results is None:
            self.compute()
        r = self._results
        proj = r["projections"]

        print("\n" + "═" * 90)
        print("  DISCOUNTED CASH FLOW — RESULTS SUMMARY")
        print("═" * 90)
        print(f"  Implied EV          : {_m(r['ev'])}")
        print(f"  Implied Equity Value: {_m(r['equity_value'])}")
        if r["price_per_share"]:
            print(f"  Price per Share     : ${r['price_per_share']:.2f}")
        print(f"  PV of FCFs          : {_m(r['pv_fcfs'])}  ({(1-r['tv_pct'])*100:.0f}% of EV)")
        print(f"  PV of Terminal Value: {_m(r['pv_terminal'])}  ({r['tv_pct']*100:.0f}% of EV)")
        print(f"  Terminal Value (GGM): {_m(r['terminal_value'])}")
        print()

        # Projection table
        fmt_proj = {
            "Year":           lambda v: str(int(v)),
            "Revenue ($M)":   lambda v: f"${v:,.0f}",
            "Growth":         lambda v: f"{v*100:.1f}%",
            "EBITDA ($M)":    lambda v: f"${v:,.0f}",
            "EBITDA Margin":  lambda v: f"{v*100:.1f}%",
            "D&A ($M)":       lambda v: f"${v:,.0f}",
            "EBIT ($M)":      lambda v: f"${v:,.0f}",
            "NOPAT ($M)":     lambda v: f"${v:,.0f}",
            "Capex ($M)":     lambda v: f"${v:,.0f}",
            "ΔNWC ($M)":      lambda v: f"${v:,.0f}",
            "FCF ($M)":       lambda v: f"${v:,.0f}",
            "PV of FCF ($M)": lambda v: f"${v:,.0f}",
        }
        rows = []
        for _, row in proj.iterrows():
            rows.append([fmt_proj[c](row[c]) for c in proj.columns])
        print(tabulate(rows, headers=proj.columns.tolist(), tablefmt="simple"))

        print("\n  SENSITIVITY — Equity Value ($M) by WACC × Terminal Growth Rate")
        print("─" * 90)
        div = 1e6 if not r["price_per_share"] else self.shares
        label = "Equity ($M)" if not r["price_per_share"] else "$/Share"
        sens_fmt = r["sensitivity"].copy()
        if r["price_per_share"]:
            # Already in $/share from compute()
            sens_disp = sens_fmt.map(lambda v: f"${v:.2f}" if not np.isnan(v) else "N/A")
        else:
            sens_disp = sens_fmt.map(lambda v: f"${v/1e6:,.0f}M" if not np.isnan(v) else "N/A")
        print(tabulate(sens_disp, headers="keys", tablefmt="simple"))
        print("═" * 90 + "\n")
