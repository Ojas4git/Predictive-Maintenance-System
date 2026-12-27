from math import pi

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AI Predictive Maintenance", page_icon="🔧", layout="wide")

ACCENT, GOOD, WARN, BAD, MUTED = "#FF8A3D", "#2DD4A7", "#FFC24B", "#FF5C6C", "#8E9BB0"
FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
TYPE_CODE = {"H": 0, "L": 1, "M": 2}  # same order as the LabelEncoder used in training
TYPE_NAME = {"L": "L · Low quality", "M": "M · Medium quality", "H": "H · High quality"}
STRAIN_LIMIT = {"L": 11000, "M": 12000, "H": 13000}

st.markdown("""
<style>
.block-container {padding-top: 2.5rem; max-width: 1200px;}
.hero {padding: 2rem 2.2rem; border-radius: 20px; border: 1px solid #263248;
       background: radial-gradient(circle at 90% 0%, rgba(255,138,61,.28), transparent 45%),
                   linear-gradient(135deg, #152036, #0E1422); margin-bottom: 1.2rem;}
.hero h1 {font-size: clamp(1.7rem, 4vw, 2.7rem); margin: .3rem 0; padding: 0; color: #fff;}
.hero p {color: #B6C2D6; margin: 0; max-width: 680px;}
.tag {color: #FF8A3D; font-weight: 700; letter-spacing: .14em; font-size: .75rem;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .8rem; margin-bottom: 1rem;}
.card {background: #141B28; border: 1px solid #263248; border-radius: 14px; padding: 1rem 1.1rem;}
.card small {color: #8E9BB0; text-transform: uppercase; letter-spacing: .08em; font-size: .7rem;}
.card b {display: block; font-size: 1.6rem; color: #fff; line-height: 1.5;}
.card span {font-size: .8rem; color: #8E9BB0;}
.status {border-radius: 14px; padding: 1rem 1.2rem; border: 1px solid; margin-bottom: .8rem;}
.status b {font-size: 1.25rem;}
.footer {text-align: center; color: #8E9BB0; font-size: .85rem; margin-top: 2rem;}
.footer a {color: #FF8A3D;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("machine_failure_xgb.pkl"), joblib.load("scaler.pkl")


model, scaler = load_model()


def predict(frame):
    return model.predict_proba(scaler.transform(frame[FEATURES]))[:, 1]


@st.cache_data
def test_set():
    """Recreate the notebook's 20% hold-out split and score it."""
    data = pd.read_csv("ai4i2020.csv")
    X = data[FEATURES].copy()
    X["Type"] = X["Type"].map(TYPE_CODE)
    _, X_test, _, y_test = train_test_split(X, data["Machine failure"], test_size=0.2, random_state=42)
    return y_test.to_numpy(), predict(X_test)


def cards(items):
    html = "".join(
        f'<div class="card"><small>{label}</small><b style="color:{colour}">{value}</b><span>{note}</span></div>'
        for label, value, note, colour in items)
    st.markdown(f'<div class="grid">{html}</div>', unsafe_allow_html=True)


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8EDF5"))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


y_true, y_prob = test_set()

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="tag">XGBOOST · AI4I 2020 · CONDITION MONITORING</div>
  <h1>🔧 AI Predictive Maintenance</h1>
  <p>Set a machine's operating conditions and see its estimated failure risk,
     the engineering limits it is crossing, and what would change the outcome.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
# type, air K, process K, rpm, torque, wear
PRESETS = {
    "✅ Normal operation": ("M", 300.0, 310.0, 1500, 40.0, 100),
    "⚠️ Worn tool, high load": ("L", 300.0, 310.0, 1350, 62.0, 205),
    "🔥 Poor heat dissipation": ("L", 302.5, 310.3, 1340, 52.0, 90),
}
KEYS = ["type", "air", "process", "rpm", "torque", "wear"]


def apply_preset():
    st.session_state.update(zip(KEYS, PRESETS[st.session_state.preset]))


for key, value in zip(KEYS, PRESETS["✅ Normal operation"]):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.header("Machine controls")
    st.selectbox("Try a scenario", list(PRESETS), key="preset", on_change=apply_preset)
    mtype = st.selectbox("Machine type", list(TYPE_NAME), format_func=TYPE_NAME.get, key="type")
    rpm = st.slider("Rotational speed (rpm)", 1000, 3000, step=10, key="rpm")
    torque = st.slider("Torque (Nm)", 0.0, 100.0, step=0.5, key="torque")
    wear = st.slider("Tool wear (min)", 0, 300, key="wear")
    air = st.slider("Air temperature (K)", 290.0, 310.0, step=0.1, key="air")
    process = st.slider("Process temperature (K)", 300.0, 320.0, step=0.1, key="process")
    st.divider()
    threshold = st.slider("Alert threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Lower values catch more failures but raise more false alarms.")

current = pd.DataFrame([[TYPE_CODE[mtype], air, process, rpm, torque, wear]], columns=FEATURES)
prob = float(predict(current)[0])

tab_diag, tab_whatif, tab_batch, tab_model = st.tabs(
    ["🩺 Diagnose", "📈 What-if", "📂 Batch scoring", "🎯 Model performance"])

# ---------- Diagnose ----------
with tab_diag:
    out_of_range = [name for name, value, low, high in [
        ("speed", rpm, 1168, 2886), ("torque", torque, 3.8, 76.6), ("tool wear", wear, 0, 253),
        ("air temperature", air, 295.3, 304.5), ("process temperature", process, 305.7, 313.8)]
        if not low <= value <= high]
    if out_of_range:
        st.warning(f"Outside the training data range: {', '.join(out_of_range)}. Treat this prediction with caution.")

    left, right = st.columns([1.1, 1])
    with left:
        level, colour = ("LOW", GOOD) if prob < 0.3 else ("MEDIUM", WARN) if prob < 0.7 else ("HIGH", BAD)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour, "thickness": 0.35},
                   "bgcolor": "#141B28", "borderwidth": 0,
                   "threshold": {"line": {"color": "#fff", "width": 3}, "value": threshold * 100}}))
        style(gauge, 290).update_layout(margin=dict(l=40, r=40, t=40, b=10))
        show(gauge)
        st.caption("Model failure score. The white line marks your alert threshold.")
    with right:
        alert = prob >= threshold
        tone = BAD if alert else GOOD
        title = "⚠️ Failure alert" if alert else "✅ No failure predicted"
        action = ("Inspect the machine before continuing the run." if alert
                  else "Continue operating and keep monitoring.")
        st.markdown(f'<div class="status" style="border-color:{tone};background:{tone}18">'
                    f'<b style="color:{tone}">{title}</b><br>{action}<br>'
                    f'<span style="color:{colour}">Risk level: {level}</span></div>', unsafe_allow_html=True)

    st.subheader("Engineering checks")
    st.caption("Failure rules documented for the AI4I 2020 dataset. They are calculated separately from the ML model.")
    power = torque * rpm * 2 * pi / 60
    delta = process - air
    strain = wear * torque
    heat_bad = delta < 8.6 and rpm < 1380
    power_bad = not 3500 <= power <= 9000
    strain_bad = strain > STRAIN_LIMIT[mtype]
    wear_bad = wear >= 200
    cards([
        ("Mechanical power", f"{power / 1000:.2f} kW", "Safe band 3.5 to 9 kW", BAD if power_bad else GOOD),
        ("Heat dissipation", f"ΔT {delta:.1f} K", "Risk if ΔT &lt; 8.6 K and speed &lt; 1380 rpm",
         BAD if heat_bad else GOOD),
        ("Overstrain", f"{strain:,.0f}", f"min·Nm, limit {STRAIN_LIMIT[mtype]:,}", BAD if strain_bad else GOOD),
        ("Tool life", f"{wear} min", "Replacement window starts near 200", WARN if wear_bad else GOOD),
    ])

# ---------- What-if ----------
with tab_whatif:
    st.subheader("How does the risk change?")
    options = {"Torque (Nm)": ("Torque [Nm]", 3.8, 76.6, torque),
               "Rotational speed (rpm)": ("Rotational speed [rpm]", 1168, 2886, rpm),
               "Tool wear (min)": ("Tool wear [min]", 0, 253, wear)}
    choice = st.radio("Vary one input, keep the others fixed", list(options), horizontal=True)
    column, low, high, now = options[choice]
    xs = np.linspace(low, high, 200)
    sweep = pd.concat([current] * len(xs), ignore_index=True)
    sweep[column] = xs
    fig = go.Figure(go.Scatter(x=xs, y=predict(sweep) * 100, mode="lines", line=dict(color=ACCENT, width=3),
                               fill="tozeroy", fillcolor="rgba(255,138,61,.12)", name="Failure score"))
    fig.add_hline(y=threshold * 100, line_dash="dash", line_color=MUTED, annotation_text="alert threshold")
    fig.add_trace(go.Scatter(x=[now], y=[prob * 100], mode="markers", name="Current setting",
                             marker=dict(size=13, color="#fff", line=dict(color=ACCENT, width=3))))
    fig.update_xaxes(title=choice, gridcolor="#1F2A3D")
    fig.update_yaxes(title="Failure score (%)", range=[0, 105], gridcolor="#1F2A3D")
    fig.update_layout(showlegend=False)
    show(style(fig, 420))

# ---------- Batch ----------
with tab_batch:
    st.subheader("Score many machines at once")
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{f}`" for f in FEATURES) + ". Type must be L, M or H.")
    sample = pd.DataFrame([[p[0], *p[1:]] for p in PRESETS.values()], columns=FEATURES)
    st.download_button("Download sample CSV", sample.to_csv(index=False), "sample_machines.csv", "text/csv")
    upload = st.file_uploader("Machine readings", type="csv")
    if upload:
        try:
            raw = pd.read_csv(upload)
            encoded = raw[FEATURES].copy()
            encoded["Type"] = encoded["Type"].map(TYPE_CODE)
            encoded = encoded.apply(pd.to_numeric)
            if encoded.empty or encoded.isna().any().any():
                raise ValueError("there are empty values or a Type other than L, M, H")
            scores = predict(encoded)
        except (KeyError, ValueError) as error:
            st.error(f"Could not score this file: {error}")
        else:
            result = raw.assign(**{"Failure score (%)": (scores * 100).round(2),
                                   "Alert": np.where(scores >= threshold, "Yes", "No")})
            result = result.sort_values("Failure score (%)", ascending=False)
            st.success(f"{(scores >= threshold).sum()} of {len(result)} machines are above the alert threshold.")
            st.dataframe(result, width="stretch", hide_index=True)
            st.download_button("Download results", result.to_csv(index=False), "predictions.csv", "text/csv")

# ---------- Performance ----------
with tab_model:
    flagged = y_prob >= threshold
    tp = int((flagged & (y_true == 1)).sum())
    fp = int((flagged & (y_true == 0)).sum())
    fn = int((~flagged & (y_true == 1)).sum())
    tn = int((~flagged & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    st.subheader(f"Held-out test set at a {threshold:.0%} threshold")
    cards([
        ("Recall", f"{recall:.0%}", f"{tp} of {tp + fn} failures caught", ACCENT),
        ("Precision", f"{precision:.0%}", f"{fp} false alarms", ACCENT),
        ("F1 score", f"{f1:.2f}", "Balance of the two", ACCENT),
        ("Accuracy", f"{(tp + tn) / len(y_true):.2%}",
         f"Always predicting healthy: {(y_true == 0).mean():.2%}", ACCENT),
    ])
    left, right = st.columns(2)
    with left:
        matrix = go.Figure(go.Heatmap(
            z=[[tn, fp], [fn, tp]], x=["Predicted healthy", "Predicted failure"],
            y=["Actual healthy", "Actual failure"], text=[[tn, fp], [fn, tp]], texttemplate="%{text}",
            colorscale=[[0, "#141B28"], [1, "#B4531C"]], showscale=False))
        matrix.update_yaxes(autorange="reversed")
        matrix.update_layout(title="Confusion matrix")
        show(style(matrix, 340))
    with right:
        order = np.argsort(model.feature_importances_)
        names = ["Machine type", "Air temp", "Process temp", "Speed", "Torque", "Tool wear"]
        bars = go.Figure(go.Bar(x=model.feature_importances_[order], y=[names[i] for i in order],
                                orientation="h", marker_color=ACCENT))
        bars.update_layout(title="Feature importance")
        show(style(bars, 340))

st.markdown('<div class="footer">Built by <b>Ojas Savkar</b> · '
            '<a href="https://github.com/Ojas4git/Predictive-Maintenance-System">Source on GitHub</a><br>'
            'Educational project trained on synthetic data. Not for real safety decisions.</div>',
            unsafe_allow_html=True)
