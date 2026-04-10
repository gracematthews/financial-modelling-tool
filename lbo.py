"""
lbo.py — Leveraged Buyout Model
Financial Modelling Tool | Grace Matthews

Models a PE buyout: capital structure, debt repayment, and exit returns.
Outputs: IRR and MOIC at varying exit multiples and hold periods.

Usage:
    from lbo import LBOModel
    model = LBOModel(
        entry_ebitda    = 100e6,
        entry_multiple  = 10.0,
        debt_pct        = 0.60,
        interest_rate   = 0.075,
        ebitda_growth   = 0.08,
        hold_period     = 5,
        exit_multiple   = 10.0,
    )
    results = model.compute()
    model.print_results()
"""

import numpy as np
import pandas as pd
from tabulate import tabulate


# ── Formatting helpers ────────────────────────────────────────────────────────

def _m(v):
    return f"${v/1e6:,.0f}M" if v is not None and not np.isnan(v) else "N/A"

def _pct(v):
    return f"{v*100:.1f}%" if v is not None and not np.isnan(v) else "N/A"

def _x(v):
    return f"{v:.2f}x" if v is not None and not np.isnan(v) else "N/A"


# ── IRR solver ────────────────────────────────────────────────────────────────

def irr(entry_equity: float, exit_equity: float, years: int) -> float:
    """
    Exact IRR for a two-cash-flow structure: invest equity at t=0, receive
    exit equity at t=n, no interim distributions.

    IRR = (exit_equity / entry_equity)^(1/n) - 1
    """
    if entry_equity <= 0 or exit_equity <= 0:
        return np.nan
    return (exit_equity / entry_equity) ** (1.0 / years) - 1


# ── LBO engine ────────────────────────────────────────────────────────────────

class LBOModel:
    """
    Leveraged Buyout model.

    Parameters
    ----------
    entry_ebitda     : LTM EBITDA at entry ($)
    entry_multiple   : Entry EV / EBITDA multiple
    debt_pct         : Debt as % of total entry EV (e.g. 0.60 = 60% debt)
    interest_rate    : Annual cash interest rate on total debt
    ebitda_growth    : Annual EBITDA growth rate (constant)
    capex_pct_ebitda : Capex as % of EBITDA (used to estimate FCF for debt paydown)
    tax_rate         : Effective corporate tax rate
    hold_period      : Investment hold period in years (used for base case)
    exit_multiple    : Base case exit EV / EBITDA multiple
    mandatory_amort  : Annual mandatory debt amortisation as % of original debt (e.g. 0.01 = 1%)
    cash_sweep       : If True, all available FCF sweeps down debt above mandatory amort
    management_option_pool : Equity dilution from management options (e.g. 0.10 = 10%)
    """

    def __init__(
        self,
        entry_ebitda:          float,
        entry_multiple:        float  = 10.0,
        debt_pct:              float  = 0.60,
        interest_rate:         float  = 0.075,
        ebitda_growth:         float  = 0.08,
        capex_pct_ebitda:      float  = 0.15,
        tax_rate:              float  = 0.25,
        hold_period:           int    = 5,
        exit_multiple:         float  = None,    # defaults to entry_multiple
        mandatory_amort:       float  = 0.01,
        cash_sweep:            bool   = True,
        management_option_pool: float = 0.0,
    ):
        self.entry_ebitda   = entry_ebitda
        self.entry_multiple = entry_multiple
        self.debt_pct       = debt_pct
        self.interest_rate  = interest_rate
        self.ebitda_growth  = ebitda_growth
        self.capex_pct      = capex_pct_ebitda
        self.tax_rate       = tax_rate
        self.hold_period    = hold_period
        self.exit_multiple  = exit_multiple if exit_multiple else entry_multiple
        self.amort_rate     = mandatory_amort
        self.cash_sweep     = cash_sweep
        self.mgmt_pool      = management_option_pool

        self._results = None

    # ── Debt schedule ─────────────────────────────────────────────────────────

    def _build_debt_schedule(self, hold_years: int) -> tuple:
        """
        Build annual debt schedule for a given hold period.

        Returns: (debt_schedule DataFrame, remaining_debt at exit, cumulative_interest)
        """
        entry_ev     = self.entry_ebitda * self.entry_multiple
        entry_debt   = entry_ev * self.debt_pct
        entry_equity = entry_ev * (1 - self.debt_pct)

        rows          = []
        debt_bop      = entry_debt    # beginning-of-period debt
        total_interest = 0.0

        for yr in range(1, hold_years + 1):
            ebitda   = self.entry_ebitda * (1 + self.ebitda_growth) ** yr
            interest = debt_bop * self.interest_rate
            ebt      = ebitda - interest
            tax      = max(ebt, 0) * self.tax_rate     # no tax credit on losses (simplified)
            net_inc  = ebt - tax
            capex    = ebitda * self.capex_pct

            # Free cash flow available for debt repayment
            # (add back non-cash items — D&A assumed embedded in EBITDA-to-FCF bridge)
            fcf_for_debt = ebitda - interest - tax - capex

            mandatory = debt_bop * self.amort_rate
            if self.cash_sweep:
                # Sweep all FCF above mandatory toward debt, but never below zero debt
                extra_sweep = max(fcf_for_debt - mandatory, 0)
                total_repaid = min(mandatory + extra_sweep, debt_bop)
            else:
                total_repaid = min(mandatory, debt_bop)

            debt_eop = debt_bop - total_repaid
            total_interest += interest

            rows.append({
                "Year":            yr,
                "EBITDA ($M)":     ebitda / 1e6,
                "Beg. Debt ($M)":  debt_bop / 1e6,
                "Interest ($M)":   interest / 1e6,
                "Net Income ($M)": net_inc / 1e6,
                "Capex ($M)":      capex / 1e6,
                "FCF ($M)":        fcf_for_debt / 1e6,
                "Debt Repaid ($M)": total_repaid / 1e6,
                "End Debt ($M)":   debt_eop / 1e6,
            })
            debt_bop = debt_eop

        schedule = pd.DataFrame(rows)
        return schedule, debt_bop, total_interest, entry_ev, entry_debt, entry_equity

    # ── Compute ──────────────────────────────────────────────────────────────

    def compute(self) -> dict:
        """
        Compute base-case LBO returns and exit sensitivity table.

        Returns
        -------
        dict with keys:
            entry_ev, entry_debt, entry_equity
            exit_ev, exit_debt, exit_equity
            moic, irr
            debt_schedule       : DataFrame
            exit_sensitivity    : dict {"irr": DataFrame, "moic": DataFrame}
        """
        schedule, exit_debt, cum_interest, entry_ev, entry_debt, entry_equity = \
            self._build_debt_schedule(self.hold_period)

        # Base-case exit
        exit_ebitda = self.entry_ebitda * (1 + self.ebitda_growth) ** self.hold_period
        exit_ev     = exit_ebitda * self.exit_multiple
        exit_equity = max(exit_ev - exit_debt, 0)

        # Dilute for management option pool at exit
        sponsor_equity = exit_equity * (1 - self.mgmt_pool)

        base_moic = sponsor_equity / entry_equity
        base_irr  = irr(entry_equity, sponsor_equity, self.hold_period)

        # Sensitivity: exit multiple (rows) × hold period (cols)
        # Build range of exit multiples around the entry multiple
        mult_range  = np.arange(
            max(self.entry_multiple * 0.6, 4),
            self.entry_multiple * 1.8 + 0.01,
            self.entry_multiple * 0.1
        )
        hold_range  = [3, 4, 5, 6, 7]

        irr_matrix  = {}
        moic_matrix = {}

        for hp in hold_range:
            _, d_exit, _, _, _, _ = self._build_debt_schedule(hp)
            exit_eb = self.entry_ebitda * (1 + self.ebitda_growth) ** hp

            irr_col  = []
            moic_col = []
            for em in mult_range:
                ev_s   = exit_eb * em
                eq_s   = max(ev_s - d_exit, 0) * (1 - self.mgmt_pool)
                m      = eq_s / entry_equity
                r      = irr(entry_equity, eq_s, hp) if eq_s > 0 else np.nan
                moic_col.append(m)
                irr_col.append(r)

            irr_matrix[f"{hp}yr"]  = irr_col
            moic_matrix[f"{hp}yr"] = moic_col

        irr_df  = pd.DataFrame(irr_matrix,  index=[f"{m:.1f}x" for m in mult_range])
        moic_df = pd.DataFrame(moic_matrix, index=[f"{m:.1f}x" for m in mult_range])
        irr_df.index.name  = "Exit Mult \\ Hold →"
        moic_df.index.name = "Exit Mult \\ Hold →"

        self._results = {
            "entry_ev":       entry_ev,
            "entry_debt":     entry_debt,
            "entry_equity":   entry_equity,
            "exit_ev":        exit_ev,
            "exit_debt":      exit_debt,
            "exit_ebitda":    exit_ebitda,
            "exit_equity":    exit_equity,
            "sponsor_equity": sponsor_equity,
            "moic":           base_moic,
            "irr":            base_irr,
            "cum_interest":   cum_interest,
            "debt_schedule":  schedule,
            "exit_sensitivity": {
                "irr":  irr_df,
                "moic": moic_df,
            },
        }
        return self._results

    # ── Print ─────────────────────────────────────────────────────────────────

    def print_results(self):
        """Pretty-print results to stdout."""
        if self._results is None:
            self.compute()
        r = self._results

        entry_ev = self.entry_ebitda * self.entry_multiple

        print("\n" + "═" * 80)
        print("  LEVERAGED BUYOUT — RETURNS SUMMARY")
        print("═" * 80)
        print(f"  Entry EBITDA     : {_m(self.entry_ebitda)}")
        print(f"  Entry Multiple   : {_x(self.entry_multiple)}")
        print(f"  Entry EV         : {_m(r['entry_ev'])}")
        print(f"  Entry Debt       : {_m(r['entry_debt'])}  ({self.debt_pct*100:.0f}% of EV)")
        print(f"  Entry Equity     : {_m(r['entry_equity'])} ({(1-self.debt_pct)*100:.0f}% of EV)")
        print()
        print(f"  Hold Period      : {self.hold_period} years")
        print(f"  Exit EBITDA      : {_m(r['exit_ebitda'])}")
        print(f"  Exit Multiple    : {_x(self.exit_multiple)}")
        print(f"  Exit EV          : {_m(r['exit_ev'])}")
        print(f"  Exit Debt        : {_m(r['exit_debt'])}")
        print(f"  Exit Equity      : {_m(r['exit_equity'])}")
        print()
        print(f"  MOIC             : {_x(r['moic'])}")
        print(f"  IRR              : {_pct(r['irr'])}")
        print()

        # Debt schedule
        print("  DEBT SCHEDULE")
        print("─" * 80)
        sched = r["debt_schedule"].copy()
        fmt_cols = [c for c in sched.columns if c != "Year"]
        display = sched.copy()
        for col in fmt_cols:
            display[col] = sched[col].map(lambda v: f"${v:,.1f}")
        print(tabulate(display, headers="keys", tablefmt="simple", showindex=False))
        print()

        # IRR sensitivity
        print("  IRR SENSITIVITY — Exit Multiple × Hold Period")
        print("─" * 80)
        irr_disp = r["exit_sensitivity"]["irr"].map(
            lambda v: f"{v*100:.1f}%" if not np.isnan(v) else "N/A"
        )
        print(tabulate(irr_disp, headers="keys", tablefmt="simple"))

        # MOIC sensitivity
        print()
        print("  MOIC SENSITIVITY — Exit Multiple × Hold Period")
        print("─" * 80)
        moic_disp = r["exit_sensitivity"]["moic"].map(
            lambda v: f"{v:.2f}x" if not np.isnan(v) else "N/A"
        )
        print(tabulate(moic_disp, headers="keys", tablefmt="simple"))
        print("═" * 80 + "\n")
