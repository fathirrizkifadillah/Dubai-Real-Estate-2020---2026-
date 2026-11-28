"""
Backward-compatible facade for KHOR GLOBAL's modular `core/` analytics package.
Implementation lives cleanly in:
  - core/formatting.py   (currency/unit conversions & significance notation)
  - core/econometrics.py (Moran's I, HC3 Hedonic OLS across DXB, JKT, SGP, LON, NYC)
  - core/finance_dss.py  (mortgage EMI, Buy-to-Let, 2D DSCR, Markowitz Dubai, Deal Screener, Explainability)
  - core/global_dss.py   (5-city tax arbitrage & Cross-Border Markowitz SLSQP)
"""

from core import *  # noqa: F401, F403
