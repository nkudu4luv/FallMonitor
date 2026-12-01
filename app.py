"""
Fall Monitor - explainable fall detection from a waist-worn motion sensor.

Single-file Streamlit app. Run locally:   streamlit run app.py
Pipeline: raw samples -> g and deg/s -> 20 Hz low-pass -> 50 Hz -> 3 s windows -> 134 features
          -> XGBoost fall probability -> exact TreeSHAP reasons -> alerts.
"""
import io
import json
import os
from fractions import Fraction

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xgboost as xgb
from plotly.subplots import make_subplots
from scipy import signal, stats
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
FS_RAW, DECIM, FS, WIN = 200, 4, 50, 150          # 3 s windows at 50 Hz
ACC_SCALE, GYR_SCALE = 2 * 16 / 2 ** 13, 2 * 2000 / 2 ** 16   # SisFall ADC counts -> g, deg/s
SOS = signal.butter(4, 20, btype="low", fs=FS_RAW, output="sos")
HOP_S, MAX_SECONDS = 0.5, 900
INK, RED, BLUE, AMBER = "#12303B", "#C9314B", "#2F6F8F", "#B7791F"


def asset_path(directory: str, filename: str) -> str:
    nested = os.path.join(HERE, directory, filename)
    if os.path.isfile(nested):
        return nested
    flat = os.path.join(HERE, filename)
    if os.path.isfile(flat):
        return flat
    raise FileNotFoundError(f"Required asset not found: {nested} or {flat}")


# measured on unseen participants (continuous recordings, XGBoost): threshold -> (falls detected %, false alarms/hour)
MEASURED = {0.5: (99.4, 2.50), 0.9: (99.1, 1.75), 0.99: (98.4, 1.25)}

DEMOS = [
    dict(file="mixed_stream.csv", label="Mixed stream: 5 daily activities and 2 falls (3 min)", truth="Two real falls, at about 124-139 s and 163-178 s.",
         segments=[(0, 100, "walking", False), (100, 112, "chair", False), (112, 124, "lying", False), (124, 139, "FALL", True),
                   (139, 151, "stumble", False), (151, 163, "sit/stand", False), (163, 178, "FALL", True)]),
    dict(file="F01_SA03.csv", label="Fall: forward slip while walking", truth="A real fall.", segments=None),
    dict(file="F07_SA03.csv", label="Fall: fainting while walking, hands on a table (cushioned)", truth="A real fall, harder to spot.", segments=None),
    dict(file="D18_SA03.csv", label="Daily activity: stumbling without falling", truth="Not a fall.", segments=None),
    dict(file="D14_SA08_R03.csv", label="Mistake: rolling over while lying", truth="Not a fall. The model raises a FALSE ALARM here.", segments=None),
    dict(file="D01_SE01.csv", label="Older adult: walking (1 min)", truth="Not a fall.", segments=None),
]

# ---------------------------------------------------------------- reading and preprocessing
def read_table(raw: bytes) -> pd.DataFrame:
    """CSV/TXT with or without header; comma, space or semicolon separated (original SisFall .txt works)."""
    text = raw.decode("utf-8", errors="ignore").replace(";", "")
    first = text.strip().splitlines()[0] if text.strip() else ""
    has_header = any(c.isalpha() for c in first.replace("e", "").replace("E", ""))
    sep = "," if "," in first else r"\s+"
    df = pd.read_csv(io.StringIO(text), sep=sep, header=0 if has_header else None, engine="python")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0, how="any")
    if df.shape[1] < 6:
        raise ValueError(f"Found {df.shape[1]} numeric columns; 6 are needed (acceleration x, y, z, then gyroscope x, y, z).")
    return df.reset_index(drop=True)


def to_50hz(x6, units, fs):
    x = np.asarray(x6, dtype=np.float64)
    if units == "counts":
        x = np.hstack([x[:, :3] * ACC_SCALE, x[:, 3:6] * GYR_SCALE])
    if fs != FS_RAW:
        fr = Fraction(FS_RAW, int(fs)).limit_denominator(50)
        x = signal.resample_poly(x, fr.numerator, fr.denominator, axis=0)
    return signal.sosfiltfilt(SOS, x, axis=0)[::DECIM].astype(np.float32)


def make_windows(x50):
    hop = int(round(HOP_S * FS))
    starts = np.arange(0, len(x50) - WIN + 1, hop)
    if len(starts) == 0:
        raise ValueError("The recording is shorter than one 3-second window.")
    return x50[starts[:, None] + np.arange(WIN)[None, :]], starts


# ---------------------------------------------------------------- features (identical to the experiments)
CH = ["ax", "ay", "az", "gx", "gy", "gz", "svm_a", "svm_g", "jerk"]


def extract_features(W):
    svm_a = np.sqrt((W[:, :, :3] ** 2).sum(2, keepdims=True))
    svm_g = np.sqrt((W[:, :, 3:6] ** 2).sum(2, keepdims=True))
    jerk = np.sqrt(((np.diff(W[:, :, :3], axis=1, prepend=W[:, :1, :3]) * FS) ** 2).sum(2, keepdims=True))
    C = np.concatenate([W, svm_a, svm_g, jerk], axis=2)
    F = {}
    for k, name in enumerate(CH):
        c = C[:, :, k]
        F[f"{name}__mean"], F[f"{name}__std"] = c.mean(1), c.std(1)
        F[f"{name}__min"], F[f"{name}__max"] = c.min(1), c.max(1)
        F[f"{name}__range"], F[f"{name}__rms"] = c.max(1) - c.min(1), np.sqrt((c ** 2).mean(1))
        F[f"{name}__skew"], F[f"{name}__kurt"] = np.nan_to_num(stats.skew(c, axis=1)), np.nan_to_num(stats.kurtosis(c, axis=1))
        q75, q25 = np.percentile(c, [75, 25], axis=1)
        F[f"{name}__iqr"] = q75 - q25
        d = c - c.mean(1, keepdims=True)
        F[f"{name}__mcr"] = ((d[:, 1:] * d[:, :-1]) < 0).mean(1)
        P, fr = np.abs(np.fft.rfft(d, axis=1)) ** 2, np.fft.rfftfreq(c.shape[1], 1 / FS)
        P1 = P[:, 1:]
        F[f"{name}__dom_freq"] = fr[1:][P1.argmax(1)]
        pn = P1 / (P1.sum(1, keepdims=True) + 1e-12)
        F[f"{name}__spec_entropy"] = -(pn * np.log2(pn + 1e-12)).sum(1)
        tot = P1.sum(1) + 1e-12
        F[f"{name}__bp_low"] = P[:, (fr >= 0.3) & (fr < 3)].sum(1) / tot
        F[f"{name}__bp_high"] = P[:, (fr >= 3) & (fr <= 20)].sum(1) / tot
    s = C[:, :, 6]
    N, T = s.shape
    p = s.argmax(1)
    F["impact__peak_svm"] = s.max(1)
    F["impact__pre_min_svm"] = np.array([s[i, max(0, p[i] - FS):p[i]].min() if p[i] > 0 else s[i, 0] for i in range(N)])
    post = [s[i, min(T - 1, p[i] + FS // 2):] for i in range(N)]
    F["impact__post_mean_svm"] = np.array([x.mean() if len(x) else s[i, -1] for i, x in enumerate(post)])
    F["impact__post_std_svm"] = np.array([x.std() if len(x) else 0.0 for x in post])
    F["impact__peak_to_post"] = F["impact__peak_svm"] / (F["impact__post_mean_svm"] + 1e-6)
    F["impact__gyro_peak"], F["impact__jerk_peak"] = C[:, :, 7].max(1), C[:, :, 8].max(1)
    g0, g1 = W[:, : FS // 2, :3].mean(1), W[:, -FS // 2:, :3].mean(1)
    cos = (g0 * g1).sum(1) / (np.linalg.norm(g0, axis=1) * np.linalg.norm(g1, axis=1) + 1e-9)
    F["impact__orientation_change_deg"] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    names = list(F)
    return np.column_stack([F[k] for k in names]).astype(np.float32), names


# ---------------------------------------------------------------- readable explanations
CHN = {"ax": "x-axis acceleration", "ay": "y-axis acceleration", "az": "z-axis acceleration", "gx": "x-axis rotation rate",
       "gy": "y-axis rotation rate", "gz": "z-axis rotation rate", "svm_a": "acceleration magnitude",
       "svm_g": "rotation-rate magnitude", "jerk": "jerk magnitude"}
STN = {"mean": "mean", "std": "variability", "min": "minimum", "max": "peak", "range": "range", "rms": "RMS", "skew": "skewness",
       "kurt": "kurtosis", "iqr": "IQR", "mcr": "mean-crossing rate", "dom_freq": "dominant frequency", "spec_entropy": "spectral entropy",
       "bp_low": "share of low-frequency power", "bp_high": "share of high-frequency power"}
IMP = {"impact__peak_svm": ("peak acceleration", "g"), "impact__pre_min_svm": ("lowest acceleration before the peak (free-fall dip)", "g"),
       "impact__post_mean_svm": ("mean acceleration after the peak", "g"), "impact__post_std_svm": ("movement variability after the peak", "g"),
       "impact__peak_to_post": ("peak-to-after-peak ratio", ""), "impact__gyro_peak": ("peak rotation rate", "deg/s"),
       "impact__jerk_peak": ("peak jerk", "g/s"), "impact__orientation_change_deg": ("body orientation change", "deg")}


def humanize(name):
    if name in IMP:
        return IMP[name]
    ch, stt = name.split("__")
    unit = "g" if ch in ("ax", "ay", "az", "svm_a") else "deg/s" if ch in ("gx", "gy", "gz", "svm_g") else ""
    if stt in ("skew", "kurt", "mcr", "spec_entropy", "bp_low", "bp_high"):
        unit = ""
    return f"{STN[stt]} of {CHN[ch]}", ("Hz" if stt == "dom_freq" else unit)


def describe(name, value):
    label, unit = humanize(name)
    return f"{label} = {value:.2f}{' ' + unit if unit else ''}"


def reason_text(prob, names, values, shap_row, thr, top=3):
    order = np.argsort(-np.abs(shap_row))[:top]
    parts = [("raises" if shap_row[i] > 0 else "lowers") + " risk: " + describe(names[i], values[i]) for i in order]
    return f"{'FALL ALERT' if prob > thr else 'No alert'} (fall probability {prob:.2f}). Main reasons: " + "; ".join(parts) + "."


# ---------------------------------------------------------------- model, analysis, alerts
@st.cache_resource
def load_model():
    m = xgb.XGBClassifier()
    m.load_model(asset_path("model", "xgb_model.json"))
    return m


@st.cache_data(show_spinner="Analysing recording...")
def analyse(raw: bytes, units: str, fs: int):
    fs = int(fs)
    df = read_table(raw)
    x6 = df.iloc[: MAX_SECONDS * fs, :6].values
    x50 = to_50hz(x6, units, fs)
    W, starts = make_windows(x50)
    F, names = extract_features(W)
    model = load_model()
    prob = model.predict_proba(F)[:, 1]
    contrib = model.get_booster().predict(xgb.DMatrix(F), pred_contribs=True)[:, :-1]   # exact TreeSHAP
    return dict(x50=x50, W=W, starts=starts, F=F, names=names, prob=prob, shap=contrib, truncated=len(df) > len(x6))


def find_events(res, thr):
    pos, st_, hop = res["prob"] > thr, res["starts"], int(round(HOP_S * FS))
    runs, cur = [], []
    for i, p in enumerate(pos):
        if p and (not cur or st_[i] - st_[cur[-1]] == hop):
            cur.append(i)
        elif p:
            runs.append(cur); cur = [i]
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        b = max(r, key=lambda i: res["prob"][i])
        xw = res["x50"][st_[b]: st_[b] + WIN]
        out.append(dict(best=b, alert_s=(st_[r[0]] + WIN) / FS, start_s=st_[r[0]] / FS, end_s=(st_[r[-1]] + WIN) / FS,
                        prob=float(res["prob"][b]), peak_g=float(np.sqrt((xw[:, :3] ** 2).sum(1)).max())))
    return out


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


# ---------------------------------------------------------------- interface
st.set_page_config(page_title="Fall Monitor", page_icon="🩺", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');
html, body, [class*="css"], button, input { font-family: 'Atkinson Hyperlegible', system-ui, sans-serif !important; }
.verdict { border-radius: 6px; padding: 1rem 1.3rem; margin: .3rem 0 1rem 0; border-left: 10px solid; }
.verdict.ok { background:#e7f2ee; border-color:#2c7a5b; color:#0f3a2b; } .verdict.fall { background:#fbe9ec; border-color:#c9314b; color:#5c1220; }
.verdict .big { font-size:1.6rem; font-weight:700; } .note { background:#eef3f5; border-radius:6px; padding:.7rem 1rem; }
</style>""", unsafe_allow_html=True)

thr = st.sidebar.slider("Alert threshold", 0.05, 0.99, 0.50, 0.01, help="Higher = fewer false alarms, slightly more missed falls.")
k = min(MEASURED, key=lambda t: abs(t - thr))
st.sidebar.markdown(f"<div class='note'>Measured on unseen participants at threshold <b>{k}</b>: <b>{MEASURED[k][0]}%</b> of falls detected, "
                    f"<b>{MEASURED[k][1]}</b> false alarms per hour.</div>", unsafe_allow_html=True)
st.sidebar.caption("Research prototype. Not a medical device.")

st.title("Fall Monitor")
st.write("Analyse a waist-sensor recording. The app finds falls and shows **why** each alert was raised.")

src = st.radio("Recording", ["Demo", "Upload my own file"], horizontal=True)
units, fs, demo = "counts", FS_RAW, None
if src == "Demo":
    demo = st.selectbox("Choose a demo", DEMOS, format_func=lambda d: d["label"])
    raw = open(asset_path("demo", demo["file"]), "rb").read()
    st.caption("Ground truth: " + demo["truth"] + " These demo participants were not used to train the model.")
else:
    up = st.file_uploader("Sensor file (.csv or .txt)", type=["csv", "txt"])
    st.caption("One row per sample, first 6 numeric columns: acceleration x, y, z, then gyroscope x, y, z. Header optional. Best with a waist-worn sensor.")
    c1, c2 = st.columns(2)
    units = "counts" if c1.radio("Units", ["SisFall raw counts", "Physical (g and deg/s)"]).startswith("SisFall") else "physical"
    fs = int(c2.number_input("Sampling rate (Hz)", 10, 1000, 200, 10))
    if up is None:
        st.info("Choose a file, or switch to a demo.")
        st.stop()
    raw = up.getvalue()

try:
    res = analyse(raw, units, fs)
except Exception as e:
    st.error(f"Could not analyse this file. {e}")
    st.stop()
if res["truncated"]:
    st.warning(f"Only the first {MAX_SECONDS // 60} minutes were analysed.")

events, prob = find_events(res, thr), res["prob"]
t_end = (res["starts"] + WIN) / FS
if events:
    more = "" if len(events) == 1 else f" (+{len(events) - 1} more)"
    st.markdown(f"<div class='verdict fall'><div class='big'>Fall detected at {mmss(events[0]['alert_s'])}{more}</div>"
                f"Strongest alert: probability {events[0]['prob']:.0%}, peak acceleration {events[0]['peak_g']:.1f} g.</div>", unsafe_allow_html=True)
else:
    st.markdown(f"<div class='verdict ok'><div class='big'>No fall detected</div>Highest fall probability: {prob.max():.1%} (threshold {thr:.0%}).</div>",
                unsafe_allow_html=True)
m1, m2, m3 = st.columns(3)
m1.metric("Recording length", mmss(len(res["x50"]) / FS)); m2.metric("Windows checked", f"{len(prob):,}"); m3.metric("Alerts", len(events))

# timeline
t50 = np.arange(len(res["x50"])) / FS
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.07,
                    subplot_titles=("Acceleration magnitude (g)", "Fall probability"))
fig.add_trace(go.Scatter(x=t50, y=np.sqrt((res["x50"][:, :3] ** 2).sum(1)), line=dict(color=INK, width=1.2), hovertemplate="%{x:.1f} s: %{y:.2f} g<extra></extra>"), 1, 1)
fig.add_trace(go.Scatter(x=t_end, y=prob, line=dict(color=BLUE, width=2), hovertemplate="%{x:.1f} s: %{y:.1%}<extra></extra>"), 2, 1)
fig.add_hline(y=thr, line=dict(color=AMBER, dash="dash"), row=2, col=1)
for e in events:
    for r in (1, 2):
        fig.add_vrect(x0=e["start_s"], x1=e["end_s"], fillcolor=RED, opacity=0.13, line_width=0, row=r, col=1)
if demo and demo["segments"]:
    for a, b, lab, is_fall in demo["segments"]:
        if is_fall:
            fig.add_vrect(x0=a, x1=b, line=dict(color="#8a9aa2", dash="dot"), fillcolor="rgba(0,0,0,0)", row=1, col=1)
fig.update_yaxes(range=[0, 1.02], tickformat=".0%", row=2, col=1)
fig.update_xaxes(title_text="Time (s)", row=2, col=1)
fig.update_layout(height=440, margin=dict(l=10, r=10, t=40, b=10), showlegend=False, plot_bgcolor="white")
st.plotly_chart(fig, width="stretch")
if demo and demo["segments"]:
    st.caption("Red bands: alerts raised by the model. Dotted outlines: periods recorded as real falls.")

# alerts and explanation
if events:
    tbl = pd.DataFrame([{"Alert": i + 1, "Time": mmss(e["alert_s"]), "Probability": round(e["prob"], 3), "Peak (g)": round(e["peak_g"], 2),
                         "Why": reason_text(prob[e["best"]], res["names"], res["F"][e["best"]], res["shap"][e["best"]], thr)} for i, e in enumerate(events)])
    st.subheader("Alerts")
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={"Why": st.column_config.TextColumn(width="large")})
    st.download_button("Download alerts (CSV)", tbl.to_csv(index=False).encode(), "alerts.csv", "text/csv")
    w = events[0]["best"]
else:
    w = int(prob.argmax())
st.subheader("Why did the model decide this?")
st.caption("Showing the strongest window." if events else "No alert was raised, so this is the window that came closest.")
sv, fv = res["shap"][w], res["F"][w]
o = np.argsort(-np.abs(sv))[:10][::-1]
bar = go.Figure(go.Bar(x=sv[o], y=[f"{humanize(res['names'][j])[0]} = {fv[j]:.2f}" for j in o], orientation="h",
                       marker_color=[RED if v > 0 else BLUE for v in sv[o]]))
bar.update_layout(height=370, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                  title=dict(text=f"Window ending at {mmss(t_end[w])}: fall probability {prob[w]:.1%}", font=dict(size=14)),
                  xaxis_title="Push towards fall (right, red) or not a fall (left, blue)")
bar.add_vline(x=0, line_color="#51656e", line_width=1)
st.plotly_chart(bar, width="stretch")
st.markdown(f"<div class='note'><b>In words:</b> {reason_text(prob[w], res['names'], fv, sv, thr)}</div>", unsafe_allow_html=True)

with st.expander("How it works, and its limits"):
    st.markdown("""
**Method.** The signal is filtered (20 Hz) and resampled to 50 Hz, cut into 3-second windows every 0.5 s, and summarised by 134 measurements.
An XGBoost model gives each window a fall probability, and exact TreeSHAP values show which measurements pushed the decision.

**Evidence.** Trained and tested on SisFall (Sucerquia et al., 2017) with participant-wise cross-validation, so test people were never in training.

**Limits.** Falls in SisFall were simulated, almost all by young adults, and only one older participant fell. Only a waist sensor was studied.
Fall-like activities (rolling over while lying, collapsing into a chair, stumbling) cause most false alarms.
Explanations describe what the model relied on, not the cause of the fall. This is a research prototype, not a medical device.
""")
