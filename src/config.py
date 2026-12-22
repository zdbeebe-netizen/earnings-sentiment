"""Shared settings for the earnings-sentiment project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # cached EDGAR documents
CHARTS = ROOT / "charts"
for p in (DATA, RAW, CHARTS):
    p.mkdir(parents=True, exist_ok=True)

# Load KEY=value lines from .env (keeps the API key out of code and git).
_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# SEC asks automated clients to identify themselves. Set SEC_USER_AGENT to
# "Your Name your@email.com" before running for real.
SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "EarningsSentimentResearch/0.1 research-project@example.com"
)

START_DATE = "2023-01-01"
END_DATE = "2026-12-20"

# 60 large caps across sectors.
TICKERS = [
    # Tech / comms
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ORCL", "CRM", "ADBE", "INTC",
    "AMD", "CSCO", "QCOM", "IBM", "NFLX", "TXN",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW",
    # Health care
    "JNJ", "PFE", "MRK", "ABBV", "LLY", "UNH", "TMO", "ABT", "BMY", "AMGN",
    # Consumer
    "WMT", "PG", "KO", "PEP", "COST", "MCD", "NKE", "SBUX", "HD", "LOW", "TGT",
    # Industrials / energy
    "CAT", "BA", "GE", "HON", "UPS", "LMT", "DE", "XOM", "CVX", "COP",
    # Other
    "DIS", "VZ", "T", "TSLA",
]
# Older SEC registrant IDs for companies that moved to a new holding company (BlackRock 2024, ExxonMobil 2026).
PRIOR_CIKS = {"XOM": [34088], "BLK": [1364742]}
BENCHMARK = "SPY"
HORIZONS = [1, 5, 20]  # trading days after the release

# Cheap, fast model for scoring.
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")
MAX_CHARS = 15000  # characters of each release sent to the LLM
