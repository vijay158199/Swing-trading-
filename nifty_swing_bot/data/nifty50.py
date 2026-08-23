"""
NIFTY 50 constituent list (NSE trading symbols).

This list changes over time as the index is periodically reconstituted.
Update it when NSE announces index changes -- the rest of the codebase only
depends on this module, never on a hard-coded list elsewhere.
"""

NIFTY_50_SYMBOLS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC", "INDUSINDBK",
    "INFY", "JSWSTEEL", "JIOFIN", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "NTPC", "NESTLEIND", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SHRIRAMFIN", "SBIN",
    "SUNPHARMA", "TCS", "TATACONSUM", "TATAMOTORS", "TATASTEEL",
    "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
]


def get_nifty50_symbols():
    """Return a copy of the current NIFTY 50 symbol list."""
    return list(NIFTY_50_SYMBOLS)


def to_nse_yfinance_symbol(symbol: str) -> str:
    """Convenience mapper for data sources that expect a `.NS` suffix."""
    return f"{symbol}.NS"
