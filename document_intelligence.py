"""
document_intelligence.py — Document parsing and AI analysis
Financial Modelling Tool | Grace Matthews

Two capabilities:
  1. extract_financials()  — read uploaded documents and pull out financial figures
  2. stream_analyst()      — stream a senior analyst response via Claude

Both use claude-sonnet-4-6. API key loaded from ~/Documents/anthropic-courses/.env.
"""

import os
import re
import json
import base64
from io import BytesIO
from pathlib import Path

import anthropic
from dotenv import load_dotenv

# ── API client ────────────────────────────────────────────────────────────────

# Load key from the courses .env file
load_dotenv(Path("~/Documents/anthropic-courses/.env").expanduser())

_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    """Return a cached Anthropic client, initialising on first call."""
    global _client
    if _client is None:
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not found. "
                "Check ~/Documents/anthropic-courses/.env"
            )
        _client = anthropic.Anthropic(api_key=key)
    return _client


MODEL = "claude-sonnet-4-6"


# ── File processing ───────────────────────────────────────────────────────────

def _excel_to_text(data: bytes) -> str:
    """
    Convert an Excel workbook to a plain-text representation Claude can read.
    Limits output to ~8 000 chars to stay within token budgets.
    """
    import openpyxl

    wb   = openpyxl.load_workbook(BytesIO(data), data_only=True)
    parts = []

    for sheet_name in wb.sheetnames:
        ws    = wb[sheet_name]
        lines = [f"=== Sheet: {sheet_name} ==="]

        for row in ws.iter_rows(values_only=True):
            if all(v is None for v in row):
                continue
            lines.append("\t".join("" if v is None else str(v) for v in row))

        parts.append("\n".join(lines))

        # Stop adding sheets once we're near the character limit
        if sum(len(p) for p in parts) > 7500:
            parts.append("... [additional sheets truncated]")
            break

    return "\n\n".join(parts)


def process_file(uploaded_file) -> list:
    """
    Convert a Streamlit UploadedFile into a list of Anthropic content blocks.

    Supported types:
      PDF   → native document block (base64)
      Image → image block (base64)
      Excel → text block (parsed via openpyxl)
    """
    name      = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()
    uploaded_file.seek(0)          # reset so caller can re-read if needed

    # ── PDF ──
    if name.endswith(".pdf"):
        b64 = base64.standard_b64encode(raw_bytes).decode()
        return [{
            "type": "document",
            "source": {
                "type":       "base64",
                "media_type": "application/pdf",
                "data":       b64,
            },
        }]

    # ── Images ──
    ext_to_mime = {
        ".png":  "image/png",
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif":  "image/gif",
    }
    for ext, mime in ext_to_mime.items():
        if name.endswith(ext):
            b64 = base64.standard_b64encode(raw_bytes).decode()
            return [{
                "type": "image",
                "source": {
                    "type":       "base64",
                    "media_type": mime,
                    "data":       b64,
                },
            }]

    # ── Excel ──
    if name.endswith((".xlsx", ".xls")):
        text = _excel_to_text(raw_bytes)
        return [{"type": "text", "text": f"[Excel file: {uploaded_file.name}]\n{text}"}]

    # ── Unknown — return as plain text ──
    try:
        text = raw_bytes.decode("utf-8", errors="replace")
        return [{"type": "text", "text": text[:8000]}]
    except Exception:
        return [{"type": "text", "text": f"[Unreadable file: {uploaded_file.name}]"}]


# ── Extraction prompts ────────────────────────────────────────────────────────

_EXTRACTION_PROMPTS: dict[str, str] = {
    "dcf": """
Extract financial metrics from the provided document(s). Return ONLY a valid JSON object with these exact keys (use null for anything not found):

{
  "company_name":          <company name, string or null>,
  "base_revenue_m":        <LTM / most recent annual revenue in $millions, number or null>,
  "ebitda_m":              <LTM EBITDA in $millions, number or null>,
  "ebitda_margin_pct":     <EBITDA margin as a percentage e.g. 25, number or null>,
  "revenue_growth_pct":    <most recent annual revenue growth rate as %, number or null>,
  "da_m":                  <D&A in $millions, number or null>,
  "da_pct_revenue":        <D&A as % of revenue, number or null>,
  "capex_m":               <annual capex in $millions, number or null>,
  "capex_pct_revenue":     <capex as % of revenue, number or null>,
  "net_debt_m":            <net debt = total debt minus cash, in $millions, number or null>,
  "shares_outstanding_m":  <diluted shares outstanding in millions, number or null>,
  "tax_rate_pct":          <effective tax rate as %, number or null>
}
""",

    "lbo": """
Extract financial metrics for an LBO model. Return ONLY a valid JSON object:

{
  "company_name":        <company name, string or null>,
  "ebitda_m":            <LTM EBITDA in $millions, number or null>,
  "revenue_m":           <LTM revenue in $millions, number or null>,
  "ebitda_margin_pct":   <EBITDA margin as %, number or null>,
  "revenue_growth_pct":  <revenue growth rate as %, number or null>,
  "capex_m":             <annual capex in $millions, number or null>,
  "capex_pct_ebitda":    <capex as % of EBITDA, number or null>,
  "net_debt_m":          <net debt in $millions, number or null>,
  "tax_rate_pct":        <effective tax rate as %, number or null>
}
""",

    "comps": """
Extract target company financial metrics. Return ONLY a valid JSON object:

{
  "target_name":         <company name, string or null>,
  "target_revenue_m":    <LTM revenue in $millions, number or null>,
  "target_ebitda_m":     <LTM EBITDA in $millions, number or null>,
  "target_ebit_m":       <LTM EBIT in $millions, number or null>,
  "target_net_income_m": <LTM net income in $millions, number or null>,
  "target_net_debt_m":   <net debt in $millions, number or null>,
  "sector":              <industry sector, string or null>,
  "suggested_tickers":   <array of 3-5 public comparable company tickers, or null>
}
""",

    "precedent": """
Extract target company financial metrics. Return ONLY a valid JSON object:

{
  "target_name":      <company name, string or null>,
  "target_revenue_m": <LTM revenue in $millions, number or null>,
  "target_ebitda_m":  <LTM EBITDA in $millions, number or null>,
  "target_net_debt_m":<net debt in $millions, number or null>,
  "sector":           <industry sector, string or null>
}
""",
}

# Human-readable labels for each field (used in the UI summary)
_FIELD_LABELS: dict[str, str] = {
    "company_name":          "Company name",
    "base_revenue_m":        "Revenue (LTM, $M)",
    "revenue_m":             "Revenue (LTM, $M)",
    "ebitda_m":              "EBITDA (LTM, $M)",
    "ebitda_margin_pct":     "EBITDA margin (%)",
    "revenue_growth_pct":    "Revenue growth (%)",
    "da_m":                  "D&A ($M)",
    "da_pct_revenue":        "D&A (% revenue)",
    "capex_m":               "Capex ($M)",
    "capex_pct_revenue":     "Capex (% revenue)",
    "capex_pct_ebitda":      "Capex (% EBITDA)",
    "net_debt_m":            "Net debt ($M)",
    "shares_outstanding_m":  "Shares outstanding (M)",
    "tax_rate_pct":          "Tax rate (%)",
    "target_name":           "Company name",
    "target_revenue_m":      "Revenue (LTM, $M)",
    "target_ebitda_m":       "EBITDA (LTM, $M)",
    "target_ebit_m":         "EBIT (LTM, $M)",
    "target_net_income_m":   "Net income (LTM, $M)",
    "target_net_debt_m":     "Net debt ($M)",
    "sector":                "Sector",
    "suggested_tickers":     "Suggested comps",
}


def _parse_json(text: str) -> dict:
    """
    Robustly extract a JSON object from Claude's response.
    Handles markdown code fences and stray surrounding text.
    """
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    # Find the outermost { ... }
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {}


# ── Public API: extraction ────────────────────────────────────────────────────

def extract_financials(
    uploaded_files: list,
    model_type: str,
    extra_context: str = "",
) -> dict:
    """
    Send uploaded documents to Claude and extract financial figures.

    Parameters
    ----------
    uploaded_files : list of Streamlit UploadedFile objects
    model_type     : "dcf" | "lbo" | "comps" | "precedent"
    extra_context  : optional text description to include alongside the documents

    Returns
    -------
    {
        "values":  dict of field → value (None if not found),
        "found":   dict of field → value for non-null entries,
        "missing": list of field names that are null,
    }
    """
    prompt = _EXTRACTION_PROMPTS.get(model_type, _EXTRACTION_PROMPTS["comps"])

    # Build content blocks: files first, then the extraction instruction
    content: list = []
    for f in uploaded_files:
        content.extend(process_file(f))

    if extra_context.strip():
        content.append({"type": "text", "text": f"Additional context:\n{extra_context}"})

    content.append({"type": "text", "text": prompt})

    client = get_client()
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": content}],
    )

    raw_values = _parse_json(response.content[0].text)

    # Determine found vs missing
    found   = {k: v for k, v in raw_values.items() if v is not None}
    missing = [k for k, v in raw_values.items() if v is None]

    return {
        "values":  raw_values,
        "found":   found,
        "missing": missing,
    }


# ── Public API: AI Analyst streaming ─────────────────────────────────────────

ANALYST_SYSTEM_PROMPT = """You are a senior investment analyst at a top-tier PE/VC fund with 15+ years across M&A, LBOs, growth equity, and public markets.

When analysing a company or deal, structure your response with these sections:

**Recommended Valuation Approach**
Which method(s) to use and exactly why — specific to this company's stage, sector, and profitability. Not every company warrants all four approaches.

**Key Metrics That Matter Here**
The 3-5 metrics that actually drive value in this sector. Skip the generic ones.

**Data Gaps**
What's missing, why it matters, and precisely where to find it (specific filings, management questions, data providers).

**Watch-outs**
Deal-specific risks, accounting nuances, or red flags that an analyst might miss.

Be direct and technical. Reference specific numbers when documents are provided. Ask targeted questions if you need more information rather than giving generic advice. Push back on assumptions when appropriate."""


def stream_analyst(api_messages: list):
    """
    Stream a Claude response for the AI Analyst conversation.

    Parameters
    ----------
    api_messages : Full conversation history in Anthropic message format.
                   Each entry: {"role": "user"|"assistant", "content": str|list}

    Yields
    ------
    str : text chunks as they arrive from the API
    """
    client = get_client()
    with client.messages.stream(
        model=MODEL,
        max_tokens=2048,
        system=ANALYST_SYSTEM_PROMPT,
        messages=api_messages,
    ) as stream:
        for text in stream.text_stream:
            yield text


def build_user_message_content(text: str, uploaded_files: list) -> list:
    """
    Build the content list for a user API message, combining text and files.

    Parameters
    ----------
    text           : User's text input
    uploaded_files : List of Streamlit UploadedFile objects (may be empty)

    Returns
    -------
    list of Anthropic content blocks
    """
    content: list = []

    for f in uploaded_files:
        content.extend(process_file(f))

    if text.strip():
        content.append({"type": "text", "text": text})

    return content
