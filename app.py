"""
app.py — Unified Financial Modelling Interface
Financial Modelling Tool | Grace Matthews

Run:
    cd ~/Documents/financial-modelling
    streamlit run app.py

Sidebar: Comparable Companies | DCF | LBO | Precedent Transactions | AI Analyst
"""

import sys
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(__file__))

from comps                  import CompsAnalysis, fetch_company_data
from dcf                    import DCFModel
from lbo                    import LBOModel
from precedent_transactions import PrecedentTransactions
import document_intelligence as di


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Financial Modelling Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stMetricValue"]  { font-size: 1.6rem; }
    [data-testid="stMetricLabel"]  { font-size: 0.8rem; color: #888; }
    .block-container               { padding-top: 1.5rem; }
    div[data-testid="stSidebarContent"] h1 { font-size: 1.3rem; }
    /* Make file uploader label smaller */
    [data-testid="stFileUploader"] label { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📊 Financial Models")
    st.divider()
    page = st.radio(
        "Select model",
        ["Comparable Companies", "DCF", "LBO",
         "Precedent Transactions", "AI Analyst"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Grace Matthews · PE/VC")


# ── Shared helpers ────────────────────────────────────────────────────────────

def _fmt_m(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"${v/1e6:,.0f}M"

def _fmt_b(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"${v/1e9:.1f}B"

def _styled(df: pd.DataFrame, fmt_fn) -> pd.io.formats.style.Styler:
    """Red-yellow-green gradient heatmap (CSS-based, no matplotlib required)."""
    def _gradient(data):
        # Collect all finite values to find range
        flat = []
        for col in data.columns:
            for v in data[col]:
                try:
                    fv = float(v)
                    if not np.isnan(fv):
                        flat.append(fv)
                except (TypeError, ValueError):
                    pass
        result = pd.DataFrame("", index=data.index, columns=data.columns)
        if not flat:
            return result
        vmin, vmax = min(flat), max(flat)
        if vmax == vmin:
            return result
        for col in data.columns:
            for idx in data.index:
                try:
                    v = float(data.loc[idx, col])
                    if np.isnan(v):
                        continue
                    t = (v - vmin) / (vmax - vmin)  # 0=red, 0.5=yellow, 1=green
                    if t < 0.5:
                        r_c, g_c = 255, int(255 * t * 2)
                    else:
                        r_c, g_c = int(255 * (2 - t * 2)), 255
                    result.loc[idx, col] = (
                        f"background-color: rgb({r_c},{g_c},0); color: black"
                    )
                except (TypeError, ValueError):
                    pass
        return result

    return df.style.apply(_gradient, axis=None).format(fmt_fn)


# ── Document extract widget (used in every model section) ─────────────────────

def _render_doc_extract(model_type: str) -> dict:
    """
    Renders an 'Extract from Document' expander in the input column.

    - Accepts PDFs, Excel workbooks, and image screenshots.
    - Calls Claude to extract financial figures.
    - Stores results in st.session_state[f"extracted_{model_type}"].
    - Returns the extracted values dict (empty dict if nothing extracted yet).
    """
    summary_key = f"extracted_{model_type}_summary"
    values_key  = f"extracted_{model_type}"

    with st.expander("📄 Extract from Document", expanded=False):
        files = st.file_uploader(
            "PDF, Excel, or screenshot of financial statements",
            type=["pdf", "xlsx", "xls", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key=f"upload_{model_type}",
            label_visibility="collapsed",
        )

        # Show previous extraction summary if it exists
        if summary_key in st.session_state:
            prev = st.session_state[summary_key]
            found_count = len(prev["found"])
            if found_count:
                st.success(f"✅ {found_count} values extracted and applied below")
                with st.expander("What was found"):
                    for k, v in prev["found"].items():
                        label = di._FIELD_LABELS.get(k, k)
                        st.write(f"**{label}**: {v}")
            if prev["missing"]:
                missing_labels = [di._FIELD_LABELS.get(k, k) for k in prev["missing"]]
                st.warning(f"⚠️ Not found: {', '.join(missing_labels)}")

        col_btn, col_clear = st.columns([3, 1])
        with col_btn:
            extract_clicked = st.button(
                "Extract Numbers",
                key=f"extract_btn_{model_type}",
                type="secondary",
                disabled=not bool(files),
                use_container_width=True,
            )
        with col_clear:
            if st.button("Clear", key=f"clear_extract_{model_type}", use_container_width=True):
                st.session_state.pop(values_key,  None)
                st.session_state.pop(summary_key, None)
                st.rerun()

        if extract_clicked and files:
            with st.spinner("Reading documents with Claude…"):
                try:
                    result = di.extract_financials(files, model_type=model_type)
                    st.session_state[values_key]  = result["values"]
                    st.session_state[summary_key] = result
                    st.rerun()   # rerun so input fields pick up the new values
                except Exception as e:
                    st.error(f"Extraction failed: {e}")

    return st.session_state.get(values_key, {})


def _v(ext: dict, key: str, default: float) -> float:
    """Return extracted numeric value or the default."""
    val = ext.get(key)
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _vs(ext: dict, key: str, default: str) -> str:
    """Return extracted string value or the default."""
    val = ext.get(key)
    return str(val) if val is not None else default


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — COMPARABLE COMPANIES
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_comps(tickers_tuple: tuple) -> list:
    return [fetch_company_data(t) for t in tickers_tuple]


def render_comps():
    st.header("Comparable Company Analysis")
    col_in, col_out = st.columns([1, 2.2], gap="large")

    with col_in:
        ext = _render_doc_extract("comps")

        st.subheader("Comparables")
        ticker_default = ", ".join(ext["suggested_tickers"]) \
            if ext.get("suggested_tickers") else "MSFT\nGOOGL\nMETA\nCRM\nNOW"
        raw_tickers = st.text_area(
            "Tickers (one per line or comma-separated)",
            value=ticker_default,
            height=120,
        )

        st.subheader("Target Company")
        target_name   = st.text_input("Company name",       value=_vs(ext, "target_name",       "Target Co."))
        target_rev    = st.number_input("LTM Revenue ($M)", value=_v(ext, "target_revenue_m",   500.0), step=10.0)
        target_ebitda = st.number_input("LTM EBITDA ($M)",  value=_v(ext, "target_ebitda_m",    120.0), step=5.0)
        target_ebit   = st.number_input("LTM EBIT ($M)",    value=_v(ext, "target_ebit_m",       95.0), step=5.0)
        target_ni     = st.number_input("LTM Net Income ($M)", value=_v(ext, "target_net_income_m", 70.0), step=5.0)
        target_nd     = st.number_input("Net Debt ($M)",    value=_v(ext, "target_net_debt_m",   50.0), step=10.0,
                                        help="Debt minus cash. Negative = net cash position.")
        run = st.button("Run Comps", type="primary", use_container_width=True)

    with col_out:
        raw   = raw_tickers.replace(",", "\n")
        tickers = [t.strip().upper() for t in raw.splitlines() if t.strip()]

        if run or "comps_data" in st.session_state:
            if run:
                with st.spinner(f"Fetching {len(tickers)} companies…"):
                    data = _fetch_comps(tuple(tickers))
                st.session_state["comps_data"] = data

            data  = st.session_state.get("comps_data", [])
            valid = [d for d in data if not d.get("error")]
            if not valid:
                st.error("No valid data returned. Check tickers and try again.")
                return

            df = pd.DataFrame(valid)

            st.subheader(f"Trading Multiples  ({len(valid)} companies)")
            display = pd.DataFrame({
                "Ticker":    df["ticker"],
                "Name":      df["name"].str[:28],
                "Mkt Cap":   df["market_cap"].map(_fmt_b),
                "EV":        df["ev"].map(_fmt_b),
                "Revenue":   df["revenue"].map(_fmt_m),
                "EBITDA":    df["ebitda"].map(_fmt_m),
                "GP Margin": df["gp_margin"].map(lambda v: f"{v*100:.1f}%" if pd.notna(v) else "N/A"),
                "EV/Rev":    df["ev_rev"].map(lambda v:    f"{v:.1f}x"    if pd.notna(v) else "N/A"),
                "EV/EBITDA": df["ev_ebitda"].map(lambda v: f"{v:.1f}x"   if pd.notna(v) else "N/A"),
                "EV/EBIT":   df["ev_ebit"].map(lambda v:   f"{v:.1f}x"   if pd.notna(v) else "N/A"),
                "P/E":       df["pe"].map(lambda v:         f"{v:.1f}x"   if pd.notna(v) else "N/A"),
            })
            st.dataframe(display, use_container_width=True, hide_index=True)

            # Stats row
            def _stat_row(col, fmt):
                s = df[col].dropna()
                if s.empty:
                    return {k: "N/A" for k in ["Mean", "Median", "25th", "75th"]}
                return {"Mean": fmt(s.mean()), "Median": fmt(s.median()),
                        "25th": fmt(s.quantile(0.25)), "75th": fmt(s.quantile(0.75))}

            xfmt = lambda v: f"{v:.1f}x"
            stats_df = pd.DataFrame({
                "EV/Revenue": _stat_row("ev_rev",    xfmt),
                "EV/EBITDA":  _stat_row("ev_ebitda", xfmt),
                "EV/EBIT":    _stat_row("ev_ebit",   xfmt),
                "P/E":        _stat_row("pe",        xfmt),
            }).T
            st.caption("Multiple statistics")
            st.dataframe(stats_df, use_container_width=True)

            # Implied valuation
            st.divider()
            st.subheader(f"Implied Valuation — {target_name}")

            def _impl(mult_col, metric_m, label):
                s = df[mult_col].dropna()
                if s.empty or metric_m is None:
                    return None
                metric = metric_m * 1e6
                nd     = target_nd * 1e6
                return {
                    "Basis":           label,
                    "Metric":          f"${metric_m:,.0f}M",
                    "25th Multiple":   f"{s.quantile(0.25):.1f}x",
                    "Median Multiple": f"{s.median():.1f}x",
                    "75th Multiple":   f"{s.quantile(0.75):.1f}x",
                    "Impl. EV (Low)":  _fmt_m(s.quantile(0.25) * metric),
                    "Impl. EV (Mid)":  _fmt_m(s.median()       * metric),
                    "Impl. EV (High)": _fmt_m(s.quantile(0.75) * metric),
                    "Impl. Eq (Low)":  _fmt_m(s.quantile(0.25) * metric - nd),
                    "Impl. Eq (Mid)":  _fmt_m(s.median()       * metric - nd),
                    "Impl. Eq (High)": _fmt_m(s.quantile(0.75) * metric - nd),
                }

            iv_rows = [r for r in [
                _impl("ev_rev",    target_rev,    "EV / Revenue"),
                _impl("ev_ebitda", target_ebitda, "EV / EBITDA"),
                _impl("ev_ebit",   target_ebit,   "EV / EBIT"),
            ] if r]

            if iv_rows:
                st.dataframe(pd.DataFrame(iv_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Enter target metrics to see implied valuation.")
        else:
            st.info("Configure inputs and click **Run Comps** to see results.")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — DCF
# ══════════════════════════════════════════════════════════════════════════════

def render_dcf():
    st.header("Discounted Cash Flow")
    col_in, col_out = st.columns([1, 2.2], gap="large")

    with col_in:
        ext = _render_doc_extract("dcf")

        st.subheader("Business")
        base_rev = st.number_input("LTM Revenue ($M)",       value=_v(ext, "base_revenue_m",       500.0), step=10.0)
        shares   = st.number_input("Shares Outstanding (M)", value=_v(ext, "shares_outstanding_m", 100.0), step=1.0)
        net_debt = st.number_input("Net Debt ($M)",          value=_v(ext, "net_debt_m",            50.0), step=10.0)

        st.subheader("Projections (5 years)")

        # If we have extracted growth/margin, seed the text inputs
        def _seed_pct_list(field_pct, defaults):
            val = ext.get(field_pct)
            if val is not None:
                try:
                    pct = float(val)
                    return ", ".join(str(round(pct * max(1 - i*0.15, 0.5), 1)) for i in range(5))
                except (TypeError, ValueError):
                    pass
            return defaults

        g_input = st.text_input(
            "Revenue Growth (%, per year or single)",
            value=_seed_pct_list("revenue_growth_pct", "15, 12, 10, 8, 7"),
            help="Comma-separated for each year, or one number applied to all.",
        )
        m_input = st.text_input(
            "EBITDA Margin (%, per year or single)",
            value=_seed_pct_list("ebitda_margin_pct", "25, 27, 28, 29, 30"),
        )

        st.subheader("Cost Assumptions")
        da_pct    = st.slider("D&A (% Revenue)",              1, 15, int(_v(ext, "da_pct_revenue",   3)))
        capex_pct = st.slider("Capex (% Revenue)",            1, 20, int(_v(ext, "capex_pct_revenue", 5)))
        nwc_pct   = st.slider("ΔWorking Capital (% Rev Δ)",   0, 30, 10)
        tax_rate  = st.slider("Tax Rate (%)",                10, 40, int(_v(ext, "tax_rate_pct",     25)))

        st.subheader("Valuation Parameters")
        wacc = st.slider("WACC (%)",                6.0, 20.0, 10.0, step=0.5)
        tgr  = st.slider("Terminal Growth Rate (%)", 0.5,  5.0,  2.5, step=0.25)

        run = st.button("Run DCF", type="primary", use_container_width=True)

    def _parse_list(text: str, n: int = 5) -> list:
        parts = [p.strip().rstrip("%") for p in text.split(",") if p.strip()]
        vals  = [float(p) / 100 for p in parts if p]
        if len(vals) == 1:
            return vals * n
        return (vals + [vals[-1]] * n)[:n]

    with col_out:
        if run:
            try:
                model = DCFModel(
                    base_revenue         = base_rev  * 1e6,
                    growth_rates         = _parse_list(g_input),
                    ebitda_margins       = _parse_list(m_input),
                    da_pct               = da_pct    / 100,
                    capex_pct            = capex_pct / 100,
                    nwc_pct              = nwc_pct   / 100,
                    tax_rate             = tax_rate  / 100,
                    wacc                 = wacc      / 100,
                    terminal_growth_rate = tgr       / 100,
                    net_debt             = net_debt  * 1e6,
                    shares_outstanding   = (shares * 1e6) if shares > 0 else None,
                )
                r = model.compute()
                st.session_state["dcf_results"] = r
                st.session_state["dcf_shares"]  = shares
            except ValueError as e:
                st.error(str(e))
                return

        if "dcf_results" not in st.session_state:
            st.info("Configure inputs and click **Run DCF** to see results.")
            return

        r  = st.session_state["dcf_results"]
        sh = st.session_state.get("dcf_shares", 0)

        tab_summary, tab_cf, tab_sens = st.tabs(["Summary", "Cash Flows", "Sensitivity"])

        with tab_summary:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Implied EV",        _fmt_m(r["ev"]))
            m2.metric("Equity Value",      _fmt_m(r["equity_value"]))
            if r["price_per_share"]:
                m3.metric("Price / Share", f"${r['price_per_share']:.2f}")
            else:
                m3.metric("PV of FCFs",    _fmt_m(r["pv_fcfs"]))
            m4.metric("PV Terminal Value", _fmt_m(r["pv_terminal"]),
                      delta=f"{r['tv_pct']*100:.0f}% of EV")

            proj = r["projections"]
            labels = [f"Y{int(y)}" for y in proj["Year"]] + ["Terminal Value"]
            values = list(proj["PV of FCF ($M)"]) + [r["pv_terminal"] / 1e6]
            fig = go.Figure(go.Bar(
                x=labels, y=values,
                marker_color=["#4A9EFF"] * len(proj) + ["#FF9F4A"],
                text=[f"${v:,.0f}M" for v in values],
                textposition="outside",
            ))
            fig.update_layout(
                title="Present Value Breakdown",
                yaxis_title="$M",
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#fafafa",
                height=340, margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab_cf:
            pd_display = r["projections"].copy()
            for c in [col for col in pd_display.columns if "$M" in col]:
                pd_display[c] = pd_display[c].map(lambda v: f"${v:,.1f}M")
            for c in ["Growth", "EBITDA Margin"]:
                pd_display[c] = pd_display[c].map(lambda v: f"{v*100:.1f}%")
            pd_display["Year"] = pd_display["Year"].astype(int)
            st.dataframe(pd_display, use_container_width=True, hide_index=True)

        with tab_sens:
            sens = r["sensitivity"]
            label = "Price / Share ($)" if r["price_per_share"] else "Equity Value ($M)"
            st.caption(f"Sensitivity — {label}  ·  WACC (rows) × Terminal Growth Rate (cols)")
            if r["price_per_share"]:
                styled = _styled(sens, lambda v: f"${v:.2f}" if not pd.isna(v) else "N/A")
            else:
                styled = _styled(sens / 1e6, lambda v: f"${v:,.0f}M" if not pd.isna(v) else "N/A")
            st.dataframe(styled, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — LBO
# ══════════════════════════════════════════════════════════════════════════════

def render_lbo():
    st.header("Leveraged Buyout")
    col_in, col_out = st.columns([1, 2.2], gap="large")

    with col_in:
        ext = _render_doc_extract("lbo")

        st.subheader("Entry")
        entry_ebitda = st.number_input("LTM EBITDA ($M)",    value=_v(ext, "ebitda_m",       100.0), step=5.0)
        entry_mult   = st.number_input("Entry Multiple (x)", value=10.0, step=0.5)
        debt_pct     = st.slider("Debt / Total EV (%)", 30, 80, 60)

        st.subheader("Debt")
        interest_rate = st.slider("Interest Rate (%)",                    4.0, 15.0, 7.5, step=0.25)
        amort_rate    = st.slider("Mandatory Amort (% of original, p.a.)", 0,    5,   1)
        cash_sweep    = st.checkbox("Cash Sweep (excess FCF pays down debt)", value=True)

        st.subheader("Operational")
        ebitda_growth = st.slider("Annual EBITDA Growth (%)",  0, 30, 8)
        capex_ebitda  = st.slider("Capex (% EBITDA)",          0, 40,
                                  int(_v(ext, "capex_pct_ebitda", 15)))
        tax_rate_lbo  = st.slider("Tax Rate (%)", 10, 40,
                                  int(_v(ext, "tax_rate_pct", 25)))

        st.subheader("Exit")
        hold_period = st.slider("Hold Period (years)", 3, 10, 5)
        exit_mult   = st.number_input("Base Exit Multiple (x)", value=10.0, step=0.5)
        mgmt_pool   = st.slider("Management Option Pool (%)", 0, 20, 0)

        run = st.button("Run LBO", type="primary", use_container_width=True)

    with col_out:
        if run:
            model = LBOModel(
                entry_ebitda           = entry_ebitda  * 1e6,
                entry_multiple         = entry_mult,
                debt_pct               = debt_pct      / 100,
                interest_rate          = interest_rate / 100,
                ebitda_growth          = ebitda_growth / 100,
                capex_pct_ebitda       = capex_ebitda  / 100,
                tax_rate               = tax_rate_lbo  / 100,
                hold_period            = hold_period,
                exit_multiple          = exit_mult,
                mandatory_amort        = amort_rate    / 100,
                cash_sweep             = cash_sweep,
                management_option_pool = mgmt_pool     / 100,
            )
            r = model.compute()
            st.session_state["lbo_results"]   = r
            st.session_state["lbo_exit_mult"] = exit_mult

        if "lbo_results" not in st.session_state:
            st.info("Configure inputs and click **Run LBO** to see results.")
            return

        r        = st.session_state["lbo_results"]
        exit_m   = st.session_state.get("lbo_exit_mult", 10.0)
        tab_sum, tab_debt, tab_exit = st.tabs(["Summary", "Debt Schedule", "Exit Scenarios"])

        with tab_sum:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Entry Equity",  _fmt_m(r["entry_equity"]))
            m2.metric("Exit Equity",   _fmt_m(r["sponsor_equity"]))
            m3.metric("MOIC",          f"{r['moic']:.2f}x")
            _irr = r["irr"]
            m4.metric("IRR", f"{_irr*100:.1f}%" if (_irr is not None and not np.isnan(_irr)) else "N/A")

            st.divider()
            ca, cb = st.columns(2)
            with ca:
                st.markdown("**Entry**")
                st.write(f"EV: {_fmt_m(r['entry_ev'])}")
                st.write(f"Debt: {_fmt_m(r['entry_debt'])}")
                st.write(f"Equity: {_fmt_m(r['entry_equity'])}")
            with cb:
                st.markdown("**Exit**")
                st.write(f"EBITDA: {_fmt_m(r['exit_ebitda'])}")
                st.write(f"EV: {_fmt_m(r['exit_ev'])}")
                st.write(f"Remaining Debt: {_fmt_m(r['exit_debt'])}")

        with tab_debt:
            sched = r["debt_schedule"].copy()
            for c in [col for col in sched.columns if col != "Year"]:
                sched[c] = sched[c].map(lambda v: f"${v:,.1f}M")
            sched["Year"] = sched["Year"].astype(int)
            st.dataframe(sched, use_container_width=True, hide_index=True)

        with tab_exit:
            st.caption("IRR Sensitivity — Exit Multiple (rows) × Hold Period (cols)")
            irr_df  = r["exit_sensitivity"]["irr"]
            moic_df = r["exit_sensitivity"]["moic"]
            st.dataframe(
                _styled(irr_df * 100, lambda v: f"{v:.1f}%" if not pd.isna(v) else "N/A"),
                use_container_width=True,
            )
            st.caption("MOIC Sensitivity")
            st.dataframe(
                _styled(moic_df, lambda v: f"{v:.2f}x" if not pd.isna(v) else "N/A"),
                use_container_width=True,
            )

            # Bar chart — IRR by hold period at base exit multiple
            base_idx = moic_df.index[moic_df.index.str.startswith(f"{exit_m:.1f}")]
            if not base_idx.empty:
                base_irrs = irr_df.loc[base_idx].iloc[0].values * 100
                fig = go.Figure(go.Bar(
                    x=irr_df.columns.tolist(), y=base_irrs,
                    marker_color="#4A9EFF",
                    text=[f"{v:.1f}%" for v in base_irrs],
                    textposition="outside",
                ))
                fig.update_layout(
                    title=f"IRR at {exit_m:.1f}x Exit Multiple by Hold Period",
                    yaxis_title="IRR (%)",
                    plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#fafafa",
                    height=320, margin=dict(t=40, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — PRECEDENT TRANSACTIONS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _load_pt() -> PrecedentTransactions:
    return PrecedentTransactions()


def render_precedent():
    st.header("Precedent Transactions")
    pt = _load_pt()

    # ── Filters ───────────────────────────────────────────────────────────────
    cf1, cf2, cf3, cf4 = st.columns(4)
    with cf1:
        sector    = st.selectbox("Sector",    ["All"] + pt.sectors)
    with cf2:
        deal_type = st.selectbox("Deal Type", ["All"] + pt.deal_types)
    with cf3:
        min_y, max_y = int(min(pt.years)), int(max(pt.years))
        year_start   = st.number_input("From Year", value=min_y, step=1, min_value=min_y, max_value=max_y)
    with cf4:
        year_end     = st.number_input("To Year",   value=max_y, step=1, min_value=min_y, max_value=max_y)

    pt.reset_filters()
    if sector    != "All": pt.filter(sector=sector,       reset=False)
    if deal_type != "All": pt.filter(deal_type=deal_type, reset=False)
    pt.filter(year_start=year_start, year_end=year_end, reset=False)

    df = pt._active
    st.subheader(f"Transactions ({len(df)})")

    if df.empty:
        st.warning("No transactions match the current filters.")
        return

    disp_map = {
        "year": "Year", "target": "Target", "acquirer": "Acquirer",
        "sector": "Sector", "deal_type": "Type",
        "ev_usd_m": "EV ($M)", "revenue_usd_m": "Revenue ($M)", "ebitda_usd_m": "EBITDA ($M)",
        "ebitda_margin": "EBITDA Mgn", "ev_revenue": "EV/Rev", "ev_ebitda": "EV/EBITDA",
        "notes": "Notes",
    }
    disp = df[[c for c in disp_map if c in df.columns]].copy().rename(columns=disp_map)
    for col in ["EV ($M)", "Revenue ($M)", "EBITDA ($M)"]:
        if col in disp.columns:
            disp[col] = disp[col].map(lambda v: f"${v:,.0f}" if pd.notna(v) else "—")
    for col in ["EV/Rev", "EV/EBITDA"]:
        if col in disp.columns:
            disp[col] = disp[col].map(lambda v: f"{v:.1f}x" if pd.notna(v) else "—")
    if "EBITDA Mgn" in disp.columns:
        disp["EBITDA Mgn"] = disp["EBITDA Mgn"].map(lambda v: f"{v*100:.1f}%" if pd.notna(v) else "—")
    st.dataframe(disp, use_container_width=True, hide_index=True, height=300)

    st.divider()
    col_stats, col_val = st.columns([1, 1.5], gap="large")

    with col_stats:
        st.subheader("Multiple Statistics")

        def _stat_block(col, label):
            s = df[col].dropna()
            if s.empty:
                return None
            return {"": label, "Mean": f"{s.mean():.1f}x", "Median": f"{s.median():.1f}x",
                    "25th": f"{s.quantile(0.25):.1f}x", "75th": f"{s.quantile(0.75):.1f}x",
                    "n": str(int(s.count()))}

        stat_rows = [r for r in [_stat_block("ev_revenue", "EV/Revenue"),
                                  _stat_block("ev_ebitda",  "EV/EBITDA")] if r]
        if stat_rows:
            st.dataframe(pd.DataFrame(stat_rows).set_index(""), use_container_width=True)

        plot_df = df.dropna(subset=["year", "ev_revenue"])
        if not plot_df.empty:
            fig = go.Figure()
            for dt, colour in [("Strategic", "#4A9EFF"), ("Financial Sponsor", "#FF9F4A")]:
                sub = plot_df[plot_df["deal_type"] == dt]
                fig.add_trace(go.Scatter(
                    x=sub["year"], y=sub["ev_revenue"], mode="markers", name=dt,
                    marker=dict(color=colour, size=9), text=sub["target"],
                    hovertemplate="%{text}<br>EV/Rev: %{y:.1f}x<extra></extra>",
                ))
            fig.update_layout(
                title="EV/Revenue by Year", yaxis_title="EV/Revenue",
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#fafafa",
                height=280, margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_val:
        st.subheader("Implied Valuation")

        ext = _render_doc_extract("precedent")

        tgt_name   = st.text_input("Target Company", value=_vs(ext, "target_name", "Target Co."), key="pt_name")
        tgt_rev    = st.number_input("LTM Revenue ($M)",  value=_v(ext, "target_revenue_m", 500.0), step=10.0, key="pt_rev")
        tgt_ebitda = st.number_input("LTM EBITDA ($M)",   value=_v(ext, "target_ebitda_m",  120.0), step=5.0,  key="pt_ebitda")
        tgt_nd     = st.number_input("Net Debt ($M)",     value=_v(ext, "target_net_debt_m",  50.0), step=10.0, key="pt_nd")

        def _pt_row(mult_col, metric_m, label):
            s = df[mult_col].dropna()
            if s.empty or metric_m is None:
                return None
            metric, nd = metric_m * 1e6, tgt_nd * 1e6
            return {
                "Basis":       label,
                "25th":        f"{s.quantile(0.25):.1f}x",
                "Median":      f"{s.median():.1f}x",
                "75th":        f"{s.quantile(0.75):.1f}x",
                "EV Low":      _fmt_m(s.quantile(0.25) * metric),
                "EV Mid":      _fmt_m(s.median()       * metric),
                "EV High":     _fmt_m(s.quantile(0.75) * metric),
                "Equity Low":  _fmt_m(s.quantile(0.25) * metric - nd),
                "Equity Mid":  _fmt_m(s.median()       * metric - nd),
                "Equity High": _fmt_m(s.quantile(0.75) * metric - nd),
            }

        iv_rows = [r for r in [
            _pt_row("ev_revenue", tgt_rev,    "EV / Revenue"),
            _pt_row("ev_ebitda",  tgt_ebitda, "EV / EBITDA"),
        ] if r]

        if iv_rows:
            st.dataframe(pd.DataFrame(iv_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No sufficient data for the current filter set.")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — AI ANALYST
# ══════════════════════════════════════════════════════════════════════════════

def render_ai_analyst():
    st.header("AI Analyst")
    st.caption("Powered by Claude Sonnet 4.6 · Remembers conversation history · Upload documents for automatic analysis")

    # ── Context panel ─────────────────────────────────────────────────────────
    with st.container():
        col_ctx, col_files = st.columns([2, 1])
        with col_ctx:
            context = st.text_area(
                "Company / deal context (optional — included with your next message)",
                height=90,
                placeholder=(
                    "e.g. We are evaluating a Series C B2B SaaS company in healthcare, "
                    "$12M ARR growing 80% YoY, burning $400K/month, no EBITDA yet…"
                ),
                key="analyst_context",
            )
        with col_files:
            files = st.file_uploader(
                "Attach documents (PDFs, Excel, screenshots)",
                type=["pdf", "xlsx", "xls", "png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="analyst_files",
                label_visibility="visible",
            )
            if st.button("🗑 Clear conversation", use_container_width=True):
                st.session_state.pop("analyst_messages", None)
                st.session_state.pop("analyst_display",  None)
                st.rerun()

    st.divider()

    # ── Conversation history ──────────────────────────────────────────────────
    for msg in st.session_state.get("analyst_display", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Chat input ────────────────────────────────────────────────────────────
    prompt = st.chat_input(
        "Ask about valuation methodology, metrics, deal risks, or upload financials for analysis…"
    )

    if prompt:
        # Combine prompt with any context text
        full_user_text = prompt
        if context.strip():
            full_user_text = f"{context.strip()}\n\n{prompt}"

        # Build content blocks for the API (files + text)
        try:
            content_blocks = di.build_user_message_content(full_user_text, files or [])
        except Exception as e:
            st.error(f"Could not process uploaded files: {e}")
            return

        # Display the user message
        display_text = prompt + (" *(+ documents attached)*" if files else "")
        if context.strip():
            display_text = f"**Context:** {context.strip()}\n\n{display_text}"

        with st.chat_message("user"):
            st.markdown(display_text)

        # Append to API message history
        if "analyst_messages" not in st.session_state:
            st.session_state["analyst_messages"] = []
        if "analyst_display"  not in st.session_state:
            st.session_state["analyst_display"]  = []

        st.session_state["analyst_messages"].append(
            {"role": "user", "content": content_blocks}
        )
        st.session_state["analyst_display"].append(
            {"role": "user", "content": display_text}
        )

        # Stream the response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response        = ""

            try:
                for chunk in di.stream_analyst(st.session_state["analyst_messages"]):
                    full_response += chunk
                    # Show streaming text with a cursor indicator
                    response_placeholder.markdown(full_response + "▌")

                # Final render without cursor
                response_placeholder.markdown(full_response)

            except Exception as e:
                if full_response:
                    # Show partial response then the error
                    response_placeholder.markdown(full_response)
                    st.warning(f"Stream interrupted: {e}")
                else:
                    st.error(f"Could not reach Claude API: {e}")
                    return

        # Save assistant response to history
        st.session_state["analyst_messages"].append(
            {"role": "assistant", "content": full_response}
        )
        st.session_state["analyst_display"].append(
            {"role": "assistant", "content": full_response}
        )


# ══════════════════════════════════════════════════════════════════════════════
#  Router
# ══════════════════════════════════════════════════════════════════════════════

if   page == "Comparable Companies":   render_comps()
elif page == "DCF":                    render_dcf()
elif page == "LBO":                    render_lbo()
elif page == "Precedent Transactions": render_precedent()
elif page == "AI Analyst":             render_ai_analyst()
