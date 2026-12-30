"""Energy Analytics Platform"""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from loads_common import energy_kwh, read_sessions, windows_of

NAMES = {"ac": "Air conditioner", "acu": "Air conditioner",
         "fans": "Fans", "lights": "Lights"}

st.set_page_config(page_title="Energy Analytics Platform", page_icon="⚡",
                   layout="wide")
st.markdown("""<style>
.stApp {background:#0b1526; color:#dbe7f7}
header[data-testid="stHeader"] {background:transparent}
.hero {background:linear-gradient(120deg,#12325c,#1b4f8a); padding:28px 32px;
       border-radius:16px; margin-bottom:24px}
.hero h1 {color:#fff; font-size:2rem; margin:0; padding:0}
.hero p {color:#b9d4f5; margin:8px 0 0}
.card {background:#12223b; border-top:4px solid #4ea1ff; border-radius:12px;
       padding:18px 20px; margin-bottom:14px}
.card .name {font-size:1.15rem; font-weight:700; color:#8cc4ff}
.card .big {font-size:2.2rem; font-weight:800; color:#fff}
.card .note {color:#9fb4d1; font-size:.9rem}
.total {background:#163a68; border-radius:16px; padding:22px; text-align:center;
        margin-bottom:14px}
.total .label {letter-spacing:.08em; font-weight:700; color:#a9d0ff}
.total .big {font-size:3rem; font-weight:800; color:#fff}
</style>
<div class="hero">
<h1>Energy Analytics Platform</h1>
<p>Upload your load readings to identify each load and see its energy use.</p>
</div>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("load_cnn.keras")
    s = np.load("scaling.npz")
    return model, s["mean"], s["std"], [str(c) for c in s["classes"]]


def identify(df):
    model, mean, std, classes = load_model()
    windows = windows_of(df)
    if not windows:
        return None, 0
    x = (np.array(windows) - mean) / std
    votes = model.predict(x, verbose=0).argmax(axis=1)
    counts = np.bincount(votes, minlength=len(classes))
    return classes[counts.argmax()], counts.max() / counts.sum()


def period(df):
    ts = df["timestamp"]
    slash = ts.astype(str).str.contains("/").any()
    t = pd.to_datetime(ts, dayfirst=bool(slash))
    a, b = t.min(), t.max()
    return (f"{a.day} {a:%B %Y}", f"{a:%I:%M %p} to {b:%I:%M %p}")


left, right = st.columns([1, 2])
area = left.number_input("Room floor area (m²)", min_value=1.0, value=None,
                         step=1.0, placeholder="Type the area, e.g. 63")
files = right.file_uploader("Load readings, one file per breaker",
                            type=["csv", "xlsx"], accept_multiple_files=True)

results = []
if files:
    st.subheader("Settings for each file")
for f in files or []:
    try:
        sessions = read_sessions(f, f.name)
    except ValueError as e:
        st.error(str(e))
        continue
    c1, c2 = st.columns([2, 1])
    date = c1.selectbox(f"Date in {f.name}", list(sessions), key="d" + f.name)
    qty = c2.number_input("Identical units", min_value=1, value=1,
                          key="q" + f.name)
    df = sessions[date]
    load, agreement = identify(df)
    if load is None:
        st.warning(f"{f.name}: not enough ON readings to identify.")
        continue
    day, hours = period(df)
    results.append(dict(load=NAMES.get(load, load), file=f.name, day=day,
                        hours=hours, qty=qty, agree=100 * agreement,
                        kwh=energy_kwh(df) * qty))

if not results:
    st.info("Upload your CSV or Excel files to see the results.")
    st.stop()

st.header("Energy results")
total = sum(r["kwh"] for r in results)
days = sorted({r["day"] for r in results})
st.write("These are the readings recorded on **" + ", ".join(days) + "**.")

eui = f"{total / area:.4f} kWh/m²" if area else "Enter floor area"
for col, label, value in zip(st.columns(2),
                             ["TOTAL ENERGY", "EUI FOR RECORDED PERIOD"],
                             [f"{total:.3f} kWh", eui]):
    col.markdown(f'<div class="total"><div class="label">{label}</div>'
                 f'<div class="big">{value}</div></div>',
                 unsafe_allow_html=True)

if len(days) > 1:
    st.caption("The files come from different days, so this total and EUI "
               "are not a daily figure.")

st.subheader("Energy per load")
for col, r in zip(st.columns(len(results)), results):
    units = f"{r['qty']} units (estimated)" if r["qty"] > 1 else "1 unit"
    col.markdown(f"""<div class="card">
<div class="name">{escape(r['load'])}</div>
<div class="big">{r['kwh']:.3f} kWh</div>
<div class="note">Readings of {r['day']}<br>{r['hours']}<br>{units}<br>
Window agreement {r['agree']:.0f}%<br>{escape(r['file'])}</div></div>""",
                 unsafe_allow_html=True)

chart = pd.DataFrame(results).groupby("load")["kwh"].sum()
st.bar_chart(chart, color="#4ea1ff", y_label="kWh")
