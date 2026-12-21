"""EDM decision support with Person 3 NSGA-II and desirability solvers."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SETTINGS = ("Current_A", "Ton_us", "Toff_us")
RESPONSES = ("MRR", "Sa", "WL")
BOUNDS = ((3.0, 14.0), (13.0, 400.0), (10.0, 150.0))
UNITS = ("mm³/min", "µm", "µm")
MODES = ("Production", "Quality", "Balanced")
METHODS = ("NSGA-II", "Desirability")
DS_BOUNDS = {"mrr": (0.08, 37.33), "sa": (1.8, 12.7), "wl": (5.17, 33.5)}
DS_WEIGHTS = {"Production": (0.70, 0.15, 0.15), "Quality": (0.10, 0.45, 0.45), "Balanced": (1/3, 1/3, 1/3)}
NSGA_RULES = {"Production": "Maximum MRR on the NSGA-II front.",
              "Quality": "Minimum sum of Sa and WL on the NSGA-II front.",
              "Balanced": "Minimum sum of normalized directional distances from the ideal on the NSGA-II front."}

def checked_prediction(predict, setting):
    x = tuple(float(v) for v in setting)
    if len(x) != 3 or not all(np.isfinite(v) and lo <= v <= hi for v, (lo, hi) in zip(x, BOUNDS)):
        raise ValueError("Settings must be within the experimental ranges.")
    result = predict(*x)
    y = tuple(float(result[k]) for k in RESPONSES)
    if not all(np.isfinite(v) and v > 0 for v in y):
        raise ValueError("Model returned a nonpositive or nonfinite prediction.")
    return dict(zip(RESPONSES, y))

def directional_improvement(baseline, proposed, key):
    direction = 1 if key == "MRR" else -1
    value = 100 * direction * (proposed - baseline) / baseline
    return 0.0 if abs(value) < 1e-10 else value

def check_solution(predict, setting, expected):
    x = np.asarray(setting, dtype=float).reshape(3)
    actual = checked_prediction(predict, x)
    if not np.allclose([actual[k] for k in RESPONSES], expected, rtol=1e-8, atol=1e-9):
        raise ValueError("Optimizer results do not match the shared prediction model.")
    return dict(zip(SETTINGS, map(float, x))) | actual

@st.cache_data(show_spinner=False)
def run_optimization(model_revision):
    """Calculate both methods once; verify every result against predict_edm."""
    from edm_models import predict_edm
    from edm_optimization_linked import run_nsga2, pick_representative_solutions
    from desirability_benchmark_linked import run_desirability
    x, y = run_nsga2(pop_size=80, n_gen=120, seed=42)
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape or x.shape[1] != 3 or len(x) == 0:
        raise ValueError("Unexpected NSGA-II result shape.")
    front = pd.DataFrame([check_solution(predict_edm, xi, yi) for xi, yi in zip(x, y)])
    reps = pick_representative_solutions(x, y)
    records = []
    for profile in MODES:
        xi, yi = reps[profile]
        records.append({"Profile": profile, "Method": "NSGA-II", **check_solution(predict_edm, xi, yi), "D": np.nan})
        xd, yd, d = run_desirability(DS_BOUNDS, weights=DS_WEIGHTS[profile], seed=42)
        if not np.isfinite(d) or not 0 <= d <= 1 + 1e-10:
            raise ValueError("Invalid composite desirability.")
        records.append({"Profile": profile, "Method": "Desirability", **check_solution(predict_edm, xd, yd), "D": float(d)})
    return front, pd.DataFrame(records)

def model_revision():
    base = Path(__file__).resolve().parent
    h = sha256()
    for name in ("edm_models.py", "final_model_params.json", "edm_optimization_linked.py", "desirability_benchmark_linked.py"):
        h.update((base / name).read_bytes())
    return h.hexdigest()

def compare_chart(baseline, selected):
    fig = go.Figure()
    changes = [directional_improvement(baseline[k], selected[k], k) for k in RESPONSES]
    fig.add_trace(go.Bar(
        x=list(RESPONSES), y=changes,
        marker_color=["#235e91" if x >= 0 else "#b76445" for x in changes],
        text=[f"{x:+.1f}%" for x in changes], textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}: %{y:+.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title="Predicted improvement by response",
        yaxis_title="Directional change (%)", xaxis_title=None,
        template="plotly_white", height=340,
        margin=dict(l=30, r=20, t=65, b=30),
        showlegend=False,
        font=dict(color="#132c4d"),
    )
    fig.add_hline(y=0, line_color="#62758b", line_width=1)
    return fig

def pareto_chart(front, baseline, current, selected, mode, method):
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=front["MRR"], y=front["Sa"], z=front["WL"],
        customdata=front[list(SETTINGS)].to_numpy(),
        mode="markers", name="NSGA-II Pareto solutions",
        marker=dict(size=3.5, opacity=0.62, color="#7497b8"),
        hovertemplate=(
            "MRR: %{x:.3f} mm³/min<br>Sa: %{y:.3f} µm<br>WL: %{z:.3f} µm"
            "<br>I: %{customdata[0]:.2f} A<br>Ton: %{customdata[1]:.2f} µs"
            "<br>Toff: %{customdata[2]:.2f} µs<extra></extra>"
        ),
    ))
    for label, y, x, color, symbol in (
        ("Current setting", baseline, current, "#b76445", "circle"),
        (f"{method} · {mode}", selected, tuple(selected[k] for k in SETTINGS), "#132c4d", "diamond"),
    ):
        fig.add_trace(go.Scatter3d(
            x=[y["MRR"]], y=[y["Sa"]], z=[y["WL"]],
            mode="markers", name=label,
            customdata=[x],
            marker=dict(size=7, color=color, symbol=symbol, line=dict(width=1, color="white")),
            hovertemplate=(
                "%{fullData.name}<br>MRR: %{x:.3f}<br>Sa: %{y:.3f}<br>WL: %{z:.3f}"
                "<br>I: %{customdata[0]:.2f} A<br>Ton: %{customdata[1]:.2f} µs"
                "<br>Toff: %{customdata[2]:.2f} µs<extra></extra>"
            ),
        ))
    fig.update_layout(
        template="plotly_white", height=510, margin=dict(l=0, r=0, t=20, b=30),
        scene=dict(xaxis_title="MRR (mm³/min) ↑", yaxis_title="Sa (µm) ↓", zaxis_title="WL (µm) ↓"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        font=dict(color="#132c4d"),
    )
    return fig

def main():
    st.set_page_config(page_title="EDM Decision Support", page_icon="⚙️", layout="wide")
    try:
        from edm_models import predict_edm
    except (ImportError, OSError) as exc:
        st.error("Put app_v3.py, edm_models.py and final_model_params.json in the same folder.")
        st.exception(exc)
        st.stop()

    st.markdown("""
    <style>
    .stApp,[data-testid="stAppViewContainer"]{background:#fff}
    [data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:2rem}
    .edm-hero{background:#132c4d;color:#fff;border-radius:12px;padding:28px 32px;margin:10px 0 24px}
    .edm-hero h1{color:#fff!important;margin:0 0 8px;font-size:clamp(27px,3vw,42px);line-height:1.15}
    .edm-hero p{color:#d5e3f3!important;margin:0;font-size:16px}
    [data-testid="stMainBlockContainer"] h2,[data-testid="stMainBlockContainer"] h3{color:#132c4d}
    .edm-card{background:#f2f6fb;border:1px solid #dbe5f0;border-top:4px solid #264e7d;border-radius:10px;padding:18px 20px;min-height:138px;box-sizing:border-box}
    .edm-card .name{font-weight:700;color:#132c4d;font-size:16px}
    .edm-card .number{font-size:30px;font-weight:700;color:#132c4d;margin:8px 0}
    .edm-card .unit,.edm-card .goal{font-size:14px;color:#4a6076}
    </style>
    <div class="edm-hero"><h1>EDM Decision Support System</h1>
    <p>Manufacturing II · Process prediction and multi-objective optimization</p></div>
    """, unsafe_allow_html=True)
    st.subheader("Current process settings")
    st.caption("Studied bounds: 3–14 A · 13–400 µs pulse-on · 10–150 µs pulse-off.")
    c1, c2, c3 = st.columns(3)
    with c1:
        current = st.number_input("Current (A)", 3.0, 14.0, 8.5, 0.1, format="%.2f")
    with c2:
        ton = st.number_input("Pulse-on time (µs)", 13.0, 400.0, 206.0, 1.0, format="%.2f")
    with c3:
        toff = st.number_input("Pulse-off time (µs)", 10.0, 150.0, 80.0, 1.0, format="%.2f")
    setting = (current, ton, toff)
    try:
        baseline = checked_prediction(predict_edm, setting)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    st.subheader("Current predicted performance")
    for col, key, label, unit, goal in zip(
        st.columns(3), RESPONSES,
        ("Material removal rate", "Surface roughness", "White layer thickness"), UNITS,
        ("↑ Maximize", "↓ Minimize", "↓ Minimize"),
    ):
        with col:
            st.markdown(f"""<div class="edm-card"><div class="name">{key} · {label}</div>
              <div class="number">{baseline[key]:.4f} <span class="unit">{unit}</span></div>
              <div class="goal">{goal}</div></div>""", unsafe_allow_html=True)
    st.divider()
    st.subheader("Multi-objective optimization")
    st.caption("Both solvers use the validated shared prediction module and the original study bounds.")
    c1, c2 = st.columns(2)
    with c1:
        method = st.radio("Optimization method", METHODS, index=1, horizontal=True)
    with c2:
        mode = st.radio("Operating priority", MODES, index=2, horizontal=True)
    if method == "NSGA-II":
        st.caption(NSGA_RULES[mode])
    else:
        w = DS_WEIGHTS[mode]
        st.caption(f"Weighted composite desirability: MRR {w[0]:.1%}, Sa {w[1]:.1%}, WL {w[2]:.1%}.")
    if st.button("Run optimization", type="primary"):
        st.session_state["optimization_active"] = True
    if not st.session_state.get("optimization_active", False):
        st.info("Run both solvers to compare recommendations and inspect the NSGA-II trade-off front.")
        return
    try:
        with st.spinner("Running NSGA-II and the three desirability profiles…"):
            front, recommendations = run_optimization(model_revision())
        selected = recommendations.loc[(recommendations["Profile"] == mode) & (recommendations["Method"] == method)].iloc[0]
    except ImportError as exc:
        st.error("Install pymoo and keep the two linked optimizer scripts beside app_v3.py.")
        st.code("python -m pip install pymoo", language="bash")
        st.exception(exc)
        return
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        st.error(f"Optimization failed: {exc}")
        return

    st.caption(f"Computed {len(front):,} NSGA-II Pareto solutions. All returned responses checked against the shared prediction module.")
    if method == "NSGA-II" and mode == "Balanced":
        quality = recommendations.loc[(recommendations["Profile"] == "Quality") & (recommendations["Method"] == "NSGA-II")].iloc[0]
        if np.allclose(selected[list(SETTINGS)].to_numpy(float), quality[list(SETTINGS)].to_numpy(float), atol=1e-6):
            st.warning("The original NSGA-II Balanced selector chose the same setting as Quality. Select Desirability to inspect its separately weighted compromise.")
    if float(selected["MRR"]) > 29.19:
        st.warning("Predicted MRR exceeds the highest measured MRR (29.19 mm³/min). This recommendation needs experimental confirmation.")
    st.subheader(f"Recommended settings · {method} / {mode}")
    for col, key, label, unit in zip(
        st.columns(3), SETTINGS, ("Current", "Pulse-on time", "Pulse-off time"), ("A", "µs", "µs"),
    ):
        with col:
            st.metric(label, f"{selected[key]:.2f} {unit}", f"{selected[key] - dict(zip(SETTINGS, setting))[key]:+.2f} {unit}", delta_color="off")
    if method == "Desirability":
        st.metric("Composite desirability (0–1)", f"{selected['D']:.3f}")
    st.subheader("Current vs. recommended")
    rows = []
    for key, unit in zip(RESPONSES, UNITS):
        b, p = baseline[key], float(selected[key])
        rows.append({"Response":key, "Unit":unit, "Current prediction":f"{b:.4f}",
                     "Recommended prediction":f"{p:.4f}",
                     "Directional improvement":f"{directional_improvement(b,p,key):+.2f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Positive percentages indicate movement in the desired direction (higher MRR, lower Sa/WL). Negative percentages indicate a trade-off. Both sets of values are model predictions, not experimental measurements.")
    st.plotly_chart(compare_chart(baseline, selected), width="stretch")
    st.subheader(f"Method comparison · {mode}")
    pair = recommendations.loc[recommendations["Profile"] == mode].drop(columns="Profile").copy()
    pair.columns = ["Method", "Current (A)", "Ton (µs)", "Toff (µs)", "MRR (mm³/min)", "Sa (µm)", "WL (µm)", "D"]
    for k in pair.columns[1:]:
        pair[k] = pair[k].map(lambda n: "—" if pd.isna(n) else f"{n:.4f}")
    st.dataframe(pair, hide_index=True, width="stretch")
    st.caption("Composite desirability D is reported for the desirability method, not NSGA-II. Its weights differ between profiles.")
    st.subheader("NSGA-II Pareto trade-offs")
    st.caption("Rotate the chart or hover over a point to inspect predicted responses and settings. A desirability solution is calculated independently and need not lie exactly on the finite NSGA-II approximation.")
    st.plotly_chart(pareto_chart(front, baseline, setting, selected, mode, method), width="stretch")
    with st.expander("Optimization methods and settings"):
        st.write("NSGA-II: population 80, 120 generations, seed 42; minimizes (−MRR, Sa, WL). Representative profile rules match Person 3's implementation.")
        st.write("Desirability: differential evolution, population 60, 120 generations, seed 42. Individual response scores use the original bounds: MRR 0.08–37.33 mm³/min, Sa 1.8–12.7 µm, WL 5.17–33.5 µm. Composite D is the weighted geometric mean.")
        st.dataframe(pd.DataFrame([{"Priority":m, "MRR weight":w[0], "Sa weight":w[1], "WL weight":w[2]} for m,w in DS_WEIGHTS.items()]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Download NSGA-II Pareto solutions", front.to_csv(index=False).encode("utf-8"), file_name="EDM_NSGAII_Pareto.csv", mime="text/csv")
    with c2:
        st.download_button("Download both methods (all profiles)", recommendations.to_csv(index=False).encode("utf-8"), file_name="EDM_Optimization_Profiles.csv", mime="text/csv")
    st.info("Exploratory decision support only. The models for surface roughness and white layer thickness have weaker validation at unseen settings; experimentally confirm any proposed settings and any predicted improvements.")

if __name__ == "__main__":
    main()
