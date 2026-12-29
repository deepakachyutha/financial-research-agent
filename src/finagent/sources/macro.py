"""US macro indicators from FRED, through the API when a key is set and the public CSV otherwise."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from .. import http
from ..config import get_settings

SERIES = {
    "DGS10": "10-year Treasury yield",
    "DGS3MO": "3-month Treasury yield",
    "T10Y2Y": "10-year minus 2-year Treasury spread",
    "CPIAUCSL": "Consumer Price Index",
    "UNRATE": "Unemployment rate",
    "FEDFUNDS": "Federal funds rate",
    "BAA10Y": "Baa corporate bond spread over 10-year Treasury",
    "VIXCLS": "VIX volatility index",
}


def series(series_id: str) -> pd.Series:
    start = (date.today() - timedelta(days=3 * 365)).isoformat()
    key = get_settings().fred_api_key
    if key:
        params = {
            "series_id": series_id,
            "api_key": key.get_secret_value(),
            "file_type": "json",
            "observation_start": start,
        }
        body = json.loads(http.get("https://api.stlouisfed.org/fred/series/observations", params))
        rows = body["observations"]
        data = pd.Series([r["value"] for r in rows], index=pd.to_datetime([r["date"] for r in rows]))
    else:
        csv = http.get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": series_id, "cosd": start})
        frame = pd.read_csv(io.BytesIO(csv), index_col=0, parse_dates=True)
        data = frame.iloc[:, 0]
    return pd.to_numeric(data, errors="coerce").dropna()


def snapshot() -> dict[str, dict]:
    """Latest value of each indicator; a series that fails to load is left out."""

    def load(series_id: str) -> dict | None:
        try:
            data = series(series_id)
            if series_id == "CPIAUCSL":
                # Match on the calendar month, because a missing month would shift a 12-row change.
                year_ago = data.get(data.index[-1] - pd.DateOffset(years=1))
                if year_ago is None:
                    return None
                value, label = (data.iloc[-1] / year_ago - 1) * 100, "CPI inflation, year over year"
            else:
                value, label = data.iloc[-1], SERIES[series_id]
            return {"label": label, "value": round(float(value), 2), "as_of": data.index[-1].date()}
        except Exception:
            return None

    with ThreadPoolExecutor(4) as pool:
        found = dict(zip(SERIES, pool.map(load, SERIES), strict=True))
    result = {k: v for k, v in found.items() if v}
    if not result:
        raise RuntimeError("FRED returned no data")
    return result
