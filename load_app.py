"""Energy Analytics Platform"""
import base64
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from fpdf import FPDF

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
.words:before {content:"";position:absolute;left:0;top:0;bottom:0;width:6px;border-radius:3px;background:linear-gradient(#4ea1ff,#1b2cff)}
.words * {position:relative;font-family:Michroma,sans-serif;color:#fff}
.kicker {letter-spacing:.3em;font-size:.8rem}
.title {font-size:clamp(2rem,4.6vw,4rem);line-height:1.15;letter-spacing:.06em;margin:10px 0 22px}
.words p {font-family:Jura,sans-serif;color:#9fb0d3}
.shot {flex:1 1 420px;text-align:center}
.shot img {width:100%;max-width:640px;filter:drop-shadow(0 25px 35px #1b2cff66)}
.sec {font-family:Michroma,sans-serif;letter-spacing:.15em;font-size:1.1rem;color:#fff;margin:30px 0 14px;border-left:5px solid #1b2cff;padding-left:12px}
.grid {display:flex;flex-wrap:wrap;gap:14px}
.card {flex:1 1 240px;background:#ffffff0a;border:1px solid #ffffff17;border-radius:6px;padding:18px 20px}
.card.hot {background:linear-gradient(135deg,#1b2cff55,#12223b)}
.lab {letter-spacing:.18em;font-size:.75rem;font-weight:700;color:#8cc4ff}
.big {font-family:Michroma,sans-serif;font-size:1.8rem;color:#fff;margin:8px 0}
.note {color:#9fb0d3;font-size:.9rem}
[data-testid="stFileUploaderDropzone"] {border:2px dashed #4ea1ff;border-radius:10px;min-height:150px;justify-content:center;flex-direction:column;gap:10px}
[data-testid="stFileUploaderDropzone"]:before {content:"Drag and drop your CSV or Excel files here";color:#fff;font-weight:700;font-size:1.1rem}
</style>""")
html(f"""<div class="nav"><span>⚡ EAP</span><span>INTELLIGENCE BEHIND EVERY WATT.</span></div>
<div class="hero"><div class="words"><div class="kicker">SMART · POWER · INSIGHT</div>
<div class="title">ENERGY<br>ANALYTICS<br>PLATFORM</div>
<p>Upload your electrical readings. Analyze energy consumption and identify peak behaviour across recorded loads.</p></div>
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


def peak_info(df):
    ts = df["timestamp"]
    t = pd.to_datetime(ts, dayfirst=bool(ts.astype(str).str.contains("/").any()))
    p = df["power_w"].reset_index(drop=True)
    i = int(p.idxmax())
    # 1 row = 1 second; keep the highest reading of every 10 s for the graph
    line = p.groupby(p.index // 10).max()
    line.index = line.index / 6
    return dict(peak=float(p.max()), at=f"{t.iloc[i]:%I:%M %p}",
                near=(p >= 0.9 * p.max()).sum() / 60,
                avg=float(p[p > 5].mean()), line=line)


def make_pdf(rows, total, eui, area, days):
    pdf = FPDF()
    pdf.add_page()

    def text(value, size=11, bold=False):
        pdf.set_font("Helvetica", "B" if bold else "", size)
        safe = str(value).encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, size * 0.55, safe, new_x="LMARGIN", new_y="NEXT")

    def table(data):
        pdf.set_font("Helvetica", "", 9)
        with pdf.table() as t:
            for row in data:
                t.row([str(v) for v in row])
        pdf.ln(4)

    text("Energy Audit Report", 18, True)
    text("Energy Analytics Platform")
    pdf.ln(3)
    text("Summary", 13, True)
    text(f"Total energy: {total:.3f} kWh")
    text(f"Floor area: {f'{area:g} m²' if area else 'not entered'}")
    text(f"EUI for recorded period: {eui + ' kWh/m²' if area else 'not available'}")
    text("Recorded on: " + ", ".join(days))
    pdf.ln(3)
    text("Energy per load", 13, True)
    table([["Load", "Date", "Time", "Units", "kWh"]] +
          [[r["load"], r["day"], r["hours"], r["qty"], f"{r['kwh']:.3f}"] for r in rows])
    text("Peak behaviour per load (one logged unit)", 13, True)
    table([["Load", "Date", "Peak W", "Peak time", "Min. near peak", "Average W (ON)"]] +
          [[r["load"], r["day"], f"{r['peak']:.0f}", r["at"], f"{r['near']:.1f}",
            f"{r['avg']:.0f}"] for r in rows])
    text("Notes: energy is computed from logged power at one reading per second. "
         "Values cover the recorded periods only, not typical daily use. "
         "Multiple units are estimates based on one logged unit.", 9)
    return bytes(pdf.output())


def period(df):
    ts = df["timestamp"]
    slash = ts.astype(str).str.contains("/").any()
    t = pd.to_datetime(ts, dayfirst=bool(slash))
    a, b = t.min(), t.max()
    return f"{a.day} {a:%B %Y}", f"{a:%I:%M %p} to {b:%I:%M %p}"


html('<div class="sec">01 · DATA INPUT</div>')
area = st.number_input("Room floor area (m²)", min_value=1.0, value=None,
                       step=1.0, placeholder="Type the area, e.g. 63")
files = st.file_uploader("Load readings, one file per breaker",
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
                            agree=100 * agreement, kwh=energy_kwh(df) * qty,
                            **peak_info(df)))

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
    html('<div class="sec">02 · ENERGY OVERVIEW</div>')
    html(f"""<div class="grid">
<div class="card hot"><div class="lab">TOTAL ENERGY</div><div class="big">{total:.3f} kWh</div></div>
<div class="card hot"><div class="lab">EUI FOR RECORDED PERIOD</div><div class="big">{eui} kWh/m²</div></div>
<div class="card"><div class="lab">READINGS RECORDED ON</div><div class="note">{'<br>'.join(days)}</div></div></div>""")
    if len(days) > 1:
        st.caption("The files come from different days, so this total and EUI are not a daily figure.")

    html('<div class="sec">03 · ENERGY ANALYSIS</div>')
    html('<h3>Energy Per Load</h3>')
    for name, items in groups.items():
        sub = sum(r["kwh"] for r in items)
        cards = "".join(
            f'<div class="card"><div class="lab">{r["day"].upper()}</div>'
            f'<div class="big">{r["kwh"]:.3f} kWh</div><div class="note">{r["hours"]}<br>'
            f'{str(r["qty"]) + " units (estimated)" if r["qty"] > 1 else "1 unit"}<br>'
            f'Window agreement {r["agree"]:.0f}%<br>{escape(r["file"])}</div></div>'
            for r in items)
        html(f'<h4>{ICONS.get(name, "⚡")} {escape(name)} — {sub:.3f} kWh</h4><div class="grid">{cards}</div>')

    st.markdown("**Total energy by load type**")
    st.bar_chart(pd.DataFrame(results).groupby("load")["kwh"].sum(),
                 color="#4ea1ff", y_label="kWh")

    html('<h3>Peak Behaviour Analysis</h3>')
    for tab, (name, items) in zip(st.tabs(list(groups)), groups.items()):
        with tab:
            for r in items:
                html(f"""<div class="grid">
<div class="card hot"><div class="lab">PEAK POWER · {r['day'].upper()}</div><div class="big">{r['peak']:.0f} W</div><div class="note">at {r['at']}</div></div>
<div class="card"><div class="lab">TIME NEAR PEAK</div><div class="big">{r['near']:.1f} min</div><div class="note">at 90% of peak or higher</div></div>
<div class="card"><div class="lab">AVERAGE WHEN ON</div><div class="big">{r['avg']:.0f} W</div></div></div>""")
                st.line_chart(r["line"], color="#4ea1ff",
                              x_label="Minutes from start", y_label="Watts")

    html('<div class="sec">04 · ENERGY AUDIT REPORT</div>')
    top = max(results, key=lambda r: r["peak"])
    big = max(groups, key=lambda n: sum(r["kwh"] for r in groups[n]))
    st.markdown(f"- **Total energy:** {total:.3f} kWh\n"
                f"- **EUI for recorded period:** {eui} kWh/m²\n"
                f"- **Most energy used:** {big}\n"
                f"- **Highest peak:** {top['load']}, {top['peak']:.0f} W on {top['day']} at {top['at']}")
    st.download_button("⬇ Download PDF report",
                       make_pdf(results, total, eui, area, days),
                       "energy_audit_report.pdf", "application/pdf")
