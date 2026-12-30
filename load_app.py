"""Energy Analytics Platform"""
import base64
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from loads_common import energy_kwh, read_sessions, windows_of

NAMES = {"ac": "Air Conditioner", "acu": "Air Conditioner",
         "fans": "Fans", "lights": "Lights"}
ORDER = ["Lights", "Fans", "Air Conditioner"]
ICONS = {"Lights": "💡", "Fans": "🌀", "Air Conditioner": "❄️"}


def img(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def html(text):
    st.markdown(text, unsafe_allow_html=True)


st.set_page_config(page_title="Energy Analytics Platform", page_icon="⚡",
                   layout="wide")
html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Michroma&family=Jura:wght@400;600;700&display=swap');
.stApp {background:radial-gradient(circle at 80% 0%,#14224a,#090d1c 55%);color:#dbe4f7;font-family:Jura,sans-serif}
header[data-testid="stHeader"] {background:transparent}
.nav {display:flex;justify-content:space-between;border-bottom:1px solid #ffffff1a;padding-bottom:14px;letter-spacing:.2em;font-size:.8rem;font-weight:700}
.hero {display:flex;flex-wrap:wrap;align-items:center;gap:24px;padding:40px 0}
.words {flex:1 1 380px;position:relative;padding-left:26px}
.words:before {content:"";position:absolute;left:0;top:0;width:60px;height:120px;background:#1b2cff}
.words * {position:relative;font-family:Michroma,sans-serif;color:#fff}
.kicker {letter-spacing:.3em;font-size:.8rem}
.title {font-size:clamp(2rem,4.6vw,4rem);line-height:1.15;letter-spacing:.06em;margin:10px 0 22px}
.words p {font-family:Jura,sans-serif;color:#9fb0d3;border-left:2px solid #4ea1ff;padding-left:14px}
.shot {flex:1 1 420px;text-align:center}
.shot img {width:100%;max-width:640px;filter:drop-shadow(0 25px 35px #1b2cff66)}
.sec {font-family:Michroma,sans-serif;letter-spacing:.15em;font-size:1.1rem;color:#fff;margin:30px 0 14px;border-left:5px solid #1b2cff;padding-left:12px}
.grid {display:flex;flex-wrap:wrap;gap:14px}
.card {flex:1 1 240px;background:#ffffff0a;border:1px solid #ffffff17;border-radius:6px;padding:18px 20px}
.card.hot {background:linear-gradient(135deg,#1b2cff55,#12223b)}
.lab {letter-spacing:.18em;font-size:.75rem;font-weight:700;color:#8cc4ff}
.big {font-family:Michroma,sans-serif;font-size:1.8rem;color:#fff;margin:8px 0}
.note {color:#9fb0d3;font-size:.9rem}
.paper {background:#fff;border-radius:8px;padding:12px}
.paper img {width:100%}
</style>""")
html(f"""<div class="nav"><span>⚡ EAP</span><span>LOADS · ENERGY · EUI</span></div>
<div class="hero"><div class="words"><div class="kicker">SMART · POWER · INSIGHT</div>
<div class="title">ENERGY<br>ANALYTICS<br>PLATFORM</div>
<p>Upload your load readings. The CNN identifies each load and the platform reports its energy use.</p></div>
<div class="shot"><img src="{img('device.png')}" alt="Our device"></div></div>""")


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
    return f"{a.day} {a:%B %Y}", f"{a:%I:%M %p} to {b:%I:%M %p}"


html('<div class="sec">UPLOAD READINGS</div>')
left, right = st.columns([1, 2])
area = left.number_input("Room floor area (m²)", min_value=1.0, value=None,
                         step=1.0, placeholder="Type the area, e.g. 63")
files = right.file_uploader("Load readings, one file per breaker",
                            type=["csv", "xlsx"], accept_multiple_files=True)

results = []
with st.expander("File settings (date and number of units)", expanded=True) if files else st.empty():
    for f in files or []:
        try:
            sessions = read_sessions(f, f.name)
        except ValueError as e:
            st.error(str(e))
            continue
        c1, c2 = st.columns([2, 1])
        date = c1.selectbox(f"Date in {f.name}", list(sessions), key="d" + f.name)
        qty = c2.number_input("Identical units", min_value=1, value=1, key="q" + f.name)
        df = sessions[date]
        load, agreement = identify(df)
        if load is None:
            st.warning(f"{f.name}: not enough ON readings to identify.")
            continue
        day, hours = period(df)
        results.append(dict(load=NAMES.get(load, load), file=f.name, date=date,
                            day=day, hours=hours, qty=qty,
                            agree=100 * agreement, kwh=energy_kwh(df) * qty))

if not results:
    st.info("Upload your CSV or Excel files to see the results.")
else:
    # group by load type, then by date
    results.sort(key=lambda r: (ORDER.index(r["load"]) if r["load"] in ORDER else 9, r["date"]))
    groups = {}
    for r in results:
        groups.setdefault(r["load"], []).append(r)
    total = sum(r["kwh"] for r in results)
    days = [d for _, d in sorted({(r["date"], r["day"]) for r in results})]
    eui = f"{total / area:.4f}" if area else "—"
    html('<div class="sec">OVERVIEW</div>')
    html(f"""<div class="grid">
<div class="card hot"><div class="lab">TOTAL ENERGY</div><div class="big">{total:.3f} kWh</div></div>
<div class="card hot"><div class="lab">EUI FOR RECORDED PERIOD</div><div class="big">{eui} kWh/m²</div></div>
<div class="card"><div class="lab">READINGS RECORDED ON</div><div class="note">{'<br>'.join(days)}</div></div></div>""")
    if len(days) > 1:
        st.caption("The files come from different days, so this total and EUI are not a daily figure.")

    html('<div class="sec">ENERGY PER LOAD</div>')
    for name, items in groups.items():
        sub = sum(r["kwh"] for r in items)
        cards = "".join(
            f'<div class="card"><div class="lab">{r["day"].upper()}</div>'
            f'<div class="big">{r["kwh"]:.3f} kWh</div><div class="note">{r["hours"]}<br>'
            f'{str(r["qty"]) + " units (estimated)" if r["qty"] > 1 else "1 unit"}<br>'
            f'Window agreement {r["agree"]:.0f}%<br>{escape(r["file"])}</div></div>'
            for r in items)
        html(f'<h4>{ICONS.get(name, "⚡")} {escape(name)} — {sub:.3f} kWh</h4><div class="grid">{cards}</div>')

    html('<div class="sec">TOTAL ENERGY BY LOAD TYPE</div>')
    st.bar_chart(pd.DataFrame(results).groupby("load")["kwh"].sum(),
                 color="#4ea1ff", y_label="kWh")

html('<div class="sec">OUR DEVICE</div>')
html(f'<div class="paper"><img src="{img("device_labeled.png")}" alt="Labelled device model"></div>')
