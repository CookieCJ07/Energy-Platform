"""Shared settings and file reading for both scripts."""
import pandas as pd

FEATURES = ["current_a", "power_w", "power_factor"]
WINDOW, STEP, ON_WATTS = 60, 10, 5   # 1 row = 1 second


def read_sessions(source, name):
    """Return {date: table}; each recording date is one session."""
    reader = pd.read_excel if name.lower().endswith(".xlsx") else pd.read_csv
    df = reader(source)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in FEATURES + ["timestamp"] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    df = df.dropna(subset=FEATURES + ["timestamp"])
    ts = df["timestamp"]
    # Text such as 04/12/2026 is day/month/year (4 December)
    slash = ts.astype(str).str.contains("/").any()
    dates = pd.to_datetime(ts, dayfirst=bool(slash)).dt.date
    return {str(d): part for d, part in df.groupby(dates)}


def windows_of(df):
    x = df[df["power_w"] > ON_WATTS][FEATURES].to_numpy(dtype="float32")
    return [x[i:i + WINDOW] for i in range(0, len(x) - WINDOW + 1, STEP)]


def energy_kwh(df):
    # Each row is 1 second: watt-seconds / 3,600,000 = kWh
    return df["power_w"].sum() / 3_600_000
