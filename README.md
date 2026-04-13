# Financial Modelling Tool

A Streamlit web app that gives finance professionals and students access to four core valuation models, plus an AI-powered document analysis module. Built as a portfolio project to demonstrate financial modelling and Python development skills.

**[Live Demo](https://financial-modelling-tool.streamlit.app)**

---

## What it does

The tool runs five analysis modules, each accessible from the sidebar:

### Comparable Company Analysis (Comps)
Values a company by comparing it to similar publicly traded peers. Enter the target company's financials alongside a set of comparable companies, and the tool calculates implied valuation ranges using EV/Revenue and EV/EBITDA multiples.

### DCF — Discounted Cash Flow
Projects a company's future free cash flows and discounts them back to present value. Outputs an implied share price and enterprise value based on your revenue growth, margin, and discount rate assumptions.

### LBO — Leveraged Buyout
Models a private equity acquisition financed with debt. Enter purchase price, leverage, and exit assumptions to calculate the projected IRR and MOIC — the two key return metrics used in PE.

### Precedent Transactions
Values a company based on what acquirers have actually paid for similar businesses in past M&A deals. Applies transaction multiples to the target's financials to derive an implied valuation range.

### AI Analyst — Document Intelligence
Upload financial documents (PDFs, Excel files, images) and the module automatically extracts key financial metrics and pre-populates the relevant model. Also includes an AI analyst chat interface for deal-specific Q&A.

> **Note:** The AI Analyst module requires an Anthropic API key configured via Streamlit Secrets to run on the live demo. The other four modules work without any API key.

---

## Tech stack

- **Python** — core application logic and financial calculations
- **Streamlit** — web interface and deployment
- **Pandas / NumPy** — data manipulation and numerical computation
- **Matplotlib / Plotly** — charts and visualisations
- **Anthropic Claude API** — document intelligence and AI analyst chat
- **openpyxl** — Excel file parsing

---

## Running locally

```bash
git clone https://github.com/gracematthews/financial-modelling-tool.git
cd financial-modelling-tool
pip install -r requirements.txt
streamlit run app.py
```

To enable the AI Analyst module locally, create a `.env` file in the project root:
