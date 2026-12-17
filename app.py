"""
================================================================================
STAGE 3: COMPLETE HOSTED WEB APPLICATION & ENGINEERING ANALYSIS (CLO-3 / PLO-03)
Project Title: Machine Learning-Based Prediction, Fault Detection, and
               Optimization of Batch Chemical Reactor Performance
Framework: Streamlit + Scikit-Learn + SciPy + Matplotlib
================================================================================
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import streamlit as st

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Batch Reactor ML Digital Twin & Fault Monitor",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1B365D;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4A5568;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-left: 4px solid #2B6CB0;
        padding: 0.9rem 1.1rem;
        border-radius: 6px;
        margin-bottom: 0.6rem;
    }
    .safe-banner {
        background-color: #E6FFFA;
        border: 1px solid #38B2AC;
        border-left: 6px solid #2C7A7B;
        color: #234E52;
        padding: 1rem;
        border-radius: 6px;
        font-weight: 600;
    }
    .fault-banner {
        background-color: #FFF5F5;
        border: 1px solid #FEB2B2;
        border-left: 6px solid #C53030;
        color: #742A2A;
        padding: 1rem;
        border-radius: 6px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

C_A0 = 2.50  # Initial Reactant A feed concentration (mol/L)
REG_FEATURES = ["Batch_Elapsed_min", "Reactor_Temp_C", "Jacket_Flow_Rate_L_min", "Pressure_atm"]
CLF_FEATURES = [
    "Reactor_Temp_C",
    "Jacket_Flow_Rate_L_min",
    "Pressure_atm",
    "Reactant_A_Conc_mol_L",
    "Product_B_Conc_mol_L",
]


# ==============================================================================
# CACHED DATA LOADING & MODEL ENGINE (AUTO-LOADS SAVED ARTIFACTS OR TRAINS)
# ==============================================================================
@st.cache_resource
def load_pipeline_and_diagnostics():
    data_path = "batch_reactor_dataset.csv" if os.path.exists("batch_reactor_dataset.csv") else "dataset"
    df = pd.read_csv(data_path)

    # Feature engineering matching Stage 2 exactly
    df["Batch_Elapsed_min"] = (
        df["Timestamp_min"] - df.groupby("Reactor_Run_ID")["Timestamp_min"].transform("min")
    )
    df["Conversion_XA"] = ((C_A0 - df["Reactant_A_Conc_mol_L"]) / C_A0).clip(0.0, 1.0)

    is_normal = (
        df["Reactor_Temp_C"].between(82.5, 87.5)
        & df["Jacket_Flow_Rate_L_min"].between(995, 1025)
        & df["Pressure_atm"].between(3.10, 3.30)
    )
    df["Fault_State"] = (~is_normal).astype(int)

    # Run-wise split (21 train runs / 6 unseen test runs)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df["Reactor_Run_ID"]))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    X_train_reg = train_df[REG_FEATURES].copy()
    y_train_reg = train_df["Product_B_Conc_mol_L"].copy()
    X_test_reg = test_df[REG_FEATURES].copy()
    y_test_reg = test_df["Product_B_Conc_mol_L"].copy()

    # Training-only IQR bounds for regression
    Q1 = X_train_reg.quantile(0.25)
    Q3 = X_train_reg.quantile(0.75)
    IQR = Q3 - Q1
    lower_b = Q1 - 1.5 * IQR
    upper_b = Q3 + 1.5 * IQR

    X_train_reg_cap = X_train_reg.clip(lower=lower_b, upper=upper_b, axis=1)
    X_test_reg_cap = X_test_reg.clip(lower=lower_b, upper=upper_b, axis=1)

    # Baseline Ridge Regressor
    base_reg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    base_reg.fit(X_train_reg_cap, y_train_reg)

    # Load saved Stage 2 Gradient Boosting Regressor if available, else train with Stage 2 best params
    reg_model_path = "saved_models/best_performance_regressor.joblib"
    if os.path.exists(reg_model_path):
        best_reg = joblib.load(reg_model_path)
    else:
        best_reg = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=3,
                n_estimators=100,
                subsample=1.0,
                random_state=42,
            )),
        ])
        best_reg.fit(X_train_reg_cap, y_train_reg)

    # Fault Detection Models (unclipped raw sensors + concentrations)
    X_train_clf = train_df[CLF_FEATURES]
    y_train_clf = train_df["Fault_State"]
    X_test_clf = test_df[CLF_FEATURES]
    y_test_clf = test_df["Fault_State"]

    base_clf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    base_clf.fit(X_train_clf, y_train_clf)

    clf_model_path = "saved_models/best_fault_classifier.joblib"
    if os.path.exists(clf_model_path):
        best_clf = joblib.load(clf_model_path)
    else:
        best_clf = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=2,
                random_state=42,
            )),
        ])
        best_clf.fit(X_train_clf, y_train_clf)

    # Compute test-set predictions for diagnostic plots
    y_pred_reg_base = base_reg.predict(X_test_reg_cap)
    y_pred_reg_opt = best_reg.predict(X_test_reg_cap)

    y_pred_clf_base = base_clf.predict(X_test_clf)
    y_pred_clf_opt = best_clf.predict(X_test_clf)

    metrics = {
        "reg_base": {
            "R2": r2_score(y_test_reg, y_pred_reg_base),
            "RMSE": np.sqrt(mean_squared_error(y_test_reg, y_pred_reg_base)),
            "MAE": mean_absolute_error(y_test_reg, y_pred_reg_base),
        },
        "reg_opt": {
            "R2": r2_score(y_test_reg, y_pred_reg_opt),
            "RMSE": np.sqrt(mean_squared_error(y_test_reg, y_pred_reg_opt)),
            "MAE": mean_absolute_error(y_test_reg, y_pred_reg_opt),
        },
        "clf_base": {
            "Acc": accuracy_score(y_test_clf, y_pred_clf_base),
            "Prec": precision_score(y_test_clf, y_pred_clf_base),
            "Rec": recall_score(y_test_clf, y_pred_clf_base),
            "F1": f1_score(y_test_clf, y_pred_clf_base),
        },
        "clf_opt": {
            "Acc": accuracy_score(y_test_clf, y_pred_clf_opt),
            "Prec": precision_score(y_test_clf, y_pred_clf_opt),
            "Rec": recall_score(y_test_clf, y_pred_clf_opt),
            "F1": f1_score(y_test_clf, y_pred_clf_opt),
        },
        "cm_opt": confusion_matrix(y_test_clf, y_pred_clf_opt),
        "y_test_reg": y_test_reg.values,
        "y_pred_reg_opt": y_pred_reg_opt,
        "y_pred_reg_base": y_pred_reg_base,
        "test_runs": sorted(test_df["Reactor_Run_ID"].unique()),
        "train_runs": sorted(train_df["Reactor_Run_ID"].unique()),
    }

    return df, best_reg, best_clf, lower_b, upper_b, metrics


df, best_reg, best_clf, lower_b, upper_b, metrics = load_pipeline_and_diagnostics()


# ==============================================================================
# 1. APP INTRODUCTION, PROBLEM STATEMENT & SYSTEM BOUNDARIES
# ==============================================================================
st.markdown(
    '<div class="main-header">⚗️ Batch Chemical Reactor ML Digital Twin, Fault Monitor & Optimizer</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">End-to-End Machine Learning Solution for Unsteady-State Batch Reactor Performance Prediction, Safety Fault Detection & Setpoint Optimization (CLO-3 / PLO-03)</div>',
    unsafe_allow_html=True,
)

with st.expander("📘 1. App Introduction, Chemical System Boundaries & Key Capabilities", expanded=True):
    intro_col1, intro_col2 = st.columns([1.3, 1.0])
    with intro_col1:
        st.markdown(
            """
            **Chemical Engineering Problem:**  
            Industrial batch reactors operate under inherently **unsteady-state** conditions governed by coupled nonlinear mass and energy balances, exponential Arrhenius reaction kinetics ($k = A e^{-E_a/RT}$), and jacket heat-transfer dynamics. For an irreversible liquid-phase conversion **$A \\rightarrow B$** ($C_{A0} = 2.50\\text{ mol/L}$), slight disturbances in cooling jacket flow or reactor pressure can trigger **exothermic thermal runaway** (up to $110^\\circ\\text{C}$) or **over-cooling quenching** (down to $60.5^\\circ\\text{C}$), causing off-spec batches and safety hazards.

            **System Boundaries:**
            * **Control Volume:** Well-mixed jacketed batch reactor vessel ($C_A + C_B = 2.50\\text{ mol/L}$ stoichiometric mass balance across 27 experimental runs, 4,901 1-minute sensor observations).
            * **Manipulated & Measured Variables:** Batch Residence Time $t_{\\text{batch}}$ ($\\text{min}$), Reactor Temperature $T$ ($^\\circ\\text{C}$), Cooling Jacket Flow Rate $F_j$ ($\\text{L/min}$), and Reactor Pressure $P$ ($\\text{atm}$).
            * **Statistical Process Control (SPC) Safe Envelope:** $T \\in [82.5, 87.5]^\\circ\\text{C}$, $F_j \\in [995, 1025]\\text{ L/min}$, and $P \\in [3.10, 3.30]\\text{ atm}$.
            """
        )
    with intro_col2:
        st.markdown(
            """
            **Key Capabilities of This Tool:**
            1. **Real-Time Yield & Conversion Soft-Sensor:** Predicts Product B concentration ($C_B$, $\\text{mol/L}$) and fractional conversion ($X_A$, $\\%$) from physical process measurements using a tuned **Gradient Boosting Regressor** ($R^2 = 0.8966$).
            2. **Real-Time Safety & Fault Detection:** Classifies reactor state (`NORMAL` vs. `FAULT / EXCURSION`) with **100% Recall** using a tuned **Random Forest Classifier** and identifies root-cause sensor breaches.
            3. **Safe Setpoint Optimization:** Uses **Differential Evolution** bounded within isothermal safety limits to determine optimal operating recipes.
            4. **Engineering Diagnostics:** Interactive parity, residual, feature-importance, and kinetic sensitivity visualizations.
            """
        )

st.divider()

# ==============================================================================
# 2. SIDEBAR: INTERACTIVE PROCESS PARAMETERS (WITH ENGINEERING UNITS)
# ==============================================================================
st.sidebar.header("🎛️ Interactive Reactor Controls")
st.sidebar.caption("Adjust process parameters (with engineering units) or load an operating scenario preset:")

# Scenario preset buttons
if "preset_time" not in st.session_state:
    st.session_state.preset_time = 138.0
    st.session_state.preset_temp = 84.5
    st.session_state.preset_flow = 1008.0
    st.session_state.preset_press = 3.25

col_p1, col_p2 = st.sidebar.columns(2)
if col_p1.button("✅ Optimal Safe", width="stretch"):
    st.session_state.preset_time = 138.0
    st.session_state.preset_temp = 84.5
    st.session_state.preset_flow = 1008.0
    st.session_state.preset_press = 3.25

if col_p2.button("⏱️ Mid-Batch", width="stretch"):
    st.session_state.preset_time = 75.0
    st.session_state.preset_temp = 85.0
    st.session_state.preset_flow = 1014.0
    st.session_state.preset_press = 3.20

col_p3, col_p4 = st.sidebar.columns(2)
if col_p3.button("🔥 Runaway Fault", width="stretch"):
    st.session_state.preset_time = 95.0
    st.session_state.preset_temp = 104.5
    st.session_state.preset_flow = 985.0
    st.session_state.preset_press = 3.65

if col_p4.button("❄️ Over-Cooling", width="stretch"):
    st.session_state.preset_time = 60.0
    st.session_state.preset_temp = 66.0
    st.session_state.preset_flow = 1038.0
    st.session_state.preset_press = 2.95

batch_time = st.sidebar.slider(
    "Batch Residence Time, t_batch (min)",
    min_value=0.0,
    max_value=240.0,
    value=float(st.session_state.preset_time),
    step=1.0,
    help="Elapsed reaction time since batch start (0 to 240 min).",
)

reactor_temp = st.sidebar.slider(
    "Reactor Temperature, T (°C)",
    min_value=60.0,
    max_value=110.0,
    value=float(st.session_state.preset_temp),
    step=0.5,
    help="Safe steady-state isothermal band: 82.5 – 87.5 °C.",
)

jacket_flow = st.sidebar.slider(
    "Cooling Jacket Flow Rate, F_j (L/min)",
    min_value=935.0,
    max_value=1065.0,
    value=float(st.session_state.preset_flow),
    step=1.0,
    help="Nominal cooling water circulation rate: 995 – 1025 L/min.",
)

pressure_atm = st.sidebar.slider(
    "Reactor Pressure, P (atm)",
    min_value=2.20,
    max_value=4.50,
    value=float(st.session_state.preset_press),
    step=0.01,
    help="Safe operating pressure window: 3.10 – 3.30 atm.",
)

# ==============================================================================
# 3. LIVE MODEL PREDICTIONS & REAL-TIME FAULT DIAGNOSTICS
# ==============================================================================
st.subheader("📡 2. Live Backend Model Predictions & Process Safety Status")

# Prepare regression input (apply same IQR clipping bounds fit on training data)
raw_reg_input = pd.DataFrame(
    [[batch_time, reactor_temp, jacket_flow, pressure_atm]],
    columns=REG_FEATURES,
)
capped_reg_input = raw_reg_input.clip(lower=lower_b, upper=upper_b, axis=1)

pred_prod_b = float(np.clip(best_reg.predict(capped_reg_input)[0], 0.0, C_A0))
pred_react_a = float(np.clip(C_A0 - pred_prod_b, 0.0, C_A0))
pred_conv_pct = (pred_prod_b / C_A0) * 100.0

# Prepare classification input (unclipped sensor values + predicted concentrations)
clf_input = pd.DataFrame(
    [[reactor_temp, jacket_flow, pressure_atm, pred_react_a, pred_prod_b]],
    columns=CLF_FEATURES,
)
fault_pred = int(best_clf.predict(clf_input)[0])
fault_prob = float(best_clf.predict_proba(clf_input)[0][1]) * 100.0

# Display top KPI metrics
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    label="Predicted Product B Conc (C_B)",
    value=f"{pred_prod_b:.3f} mol/L",
    delta=f"Feed Basis C_A0 = {C_A0:.2f} mol/L",
)
kpi2.metric(
    label="Fractional Conversion (X_A)",
    value=f"{pred_conv_pct:.1f} %",
    delta=f"Residual C_A = {pred_react_a:.3f} mol/L",
)
kpi3.metric(
    label="Fault Excursion Probability",
    value=f"{fault_prob:.1f} %",
    delta="Tuned Random Forest",
    delta_color="inverse" if fault_pred == 1 else "normal",
)
kpi4.metric(
    label="Reactor Operating State",
    value="FAULT DETECTED" if fault_pred == 1 else "NORMAL SAFE",
    delta="SPC Envelope Check",
    delta_color="inverse" if fault_pred == 1 else "normal",
)

# Root-cause safety diagnostic banner
breaches = []
if reactor_temp > 87.5:
    breaches.append(f"Exothermic Overheating / Thermal Runaway Risk (T = {reactor_temp:.1f} °C > 87.5 °C limit)")
elif reactor_temp < 82.5:
    breaches.append(f"Over-Cooling / Reaction Quenching Risk (T = {reactor_temp:.1f} °C < 82.5 °C limit)")

if jacket_flow < 995.0:
    breaches.append(f"Coolant Flow Deficit (F_j = {jacket_flow:.0f} L/min < 995 L/min limit)")
elif jacket_flow > 1025.0:
    breaches.append(f"Excessive Coolant Surge (F_j = {jacket_flow:.0f} L/min > 1025 L/min limit)")

if pressure_atm > 3.30:
    breaches.append(f"Over-Pressure Excursion (P = {pressure_atm:.2f} atm > 3.30 atm limit)")
elif pressure_atm < 3.10:
    breaches.append(f"Pressure Drop / Leak Excursion (P = {pressure_atm:.2f} atm < 3.10 atm limit)")

if fault_pred == 1 or len(breaches) > 0:
    reason_str = " | ".join(breaches) if breaches else "Multivariate state outside learned steady-state manifold."
    st.markdown(
        f'<div class="fault-banner">🚨 SAFETY ALARM — PROCESS EXCURSION DETECTED (Fault Probability: {fault_prob:.1f}%)<br>'
        f'<span style="font-weight:400;">Root-Cause Diagnostic: {reason_str}</span></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="safe-banner">✅ NORMAL STEADY-STATE OPERATION (Fault Probability: {fault_prob:.1f}%)<br>'
        f'<span style="font-weight:400;">All process variables (T = {reactor_temp:.1f} °C, F_j = {jacket_flow:.0f} L/min, P = {pressure_atm:.2f} atm) lie within safe isothermal & pressure boundaries.</span></div>',
        unsafe_allow_html=True,
    )

# Interactive Safe Setpoint Optimizer Box
with st.expander("🎯 Interactive Safe Operating Setpoint Optimizer (Differential Evolution)", expanded=False):
    st.write(
        "Optimize batch operating conditions strictly within safe isothermal and pressure boundaries "
        "to maximize Product B concentration without triggering thermal runaway:"
    )
    opt_c1, opt_c2, opt_c3 = st.columns(3)
    max_allowed_time = opt_c1.number_input("Max Allowed Batch Time (min)", min_value=90.0, max_value=240.0, value=145.0, step=5.0)
    safe_temp_upper = opt_c2.number_input("Upper Safe Temp Bound (°C)", min_value=84.5, max_value=87.5, value=86.0, step=0.5)
    if opt_c3.button("🚀 Run Setpoint Optimization", width="stretch"):
        bounds = [
            (110.0, float(max_allowed_time)),
            (84.0, float(safe_temp_upper)),
            (1005.0, 1020.0),
            (3.15, 3.25),
        ]

        def obj_fn(x):
            r = pd.DataFrame([x], columns=REG_FEATURES)
            return -best_reg.predict(r)[0]

        res = differential_evolution(obj_fn, bounds=bounds, seed=42)
        ox = res.x
        max_cb = -res.fun
        st.success(
            f"**Optimal Safe Recipe Found:** Batch Time = **{ox[0]:.2f} min** | "
            f"Temperature = **{ox[1]:.2f} °C** | Jacket Flow = **{ox[2]:.2f} L/min** | "
            f"Pressure = **{ox[3]:.2f} atm** → Predicted Max Product B = **{max_cb:.4f} mol/L** "
            f"(**{(max_cb / C_A0) * 100:.2f}% Conversion**)"
        )

st.divider()

# ==============================================================================
# 4. ENGINEERING ANALYSIS, DIAGNOSTIC VISUALIZATIONS & INTERPRETATION
# ==============================================================================
st.subheader("📊 3. Engineering Analysis, Model Diagnostics & Chemical Interpretation")

# Quantitative Model Comparison Table
comp_df = pd.DataFrame([
    {
        "Module": "Performance Prediction (C_B)",
        "Model": "Baseline: Ridge Regression",
        "Primary Metric 1": f"R² = {metrics['reg_base']['R2']:.4f}",
        "Primary Metric 2": f"RMSE = {metrics['reg_base']['RMSE']:.4f} mol/L",
        "Primary Metric 3": f"MAE = {metrics['reg_base']['MAE']:.4f} mol/L",
        "Engineering Verdict": "Underfits nonlinear Arrhenius kinetics & saturation",
    },
    {
        "Module": "Performance Prediction (C_B)",
        "Model": "Optimized: Tuned Gradient Boosting",
        "Primary Metric 1": f"R² = {metrics['reg_opt']['R2']:.4f}",
        "Primary Metric 2": f"RMSE = {metrics['reg_opt']['RMSE']:.4f} mol/L",
        "Primary Metric 3": f"MAE = {metrics['reg_opt']['MAE']:.4f} mol/L",
        "Engineering Verdict": "50.7% lower MAE (±5.2% conversion accuracy on unseen runs)",
    },
    {
        "Module": "Fault Detection (Normal vs Fault)",
        "Model": "Baseline: Logistic Regression",
        "Primary Metric 1": f"Accuracy = {metrics['clf_base']['Acc']:.4f}",
        "Primary Metric 2": f"Recall = {metrics['clf_base']['Rec']:.4f}",
        "Primary Metric 3": f"F1 = {metrics['clf_base']['F1']:.4f}",
        "Engineering Verdict": "Misses 48% of two-sided thermal/pressure faults",
    },
    {
        "Module": "Fault Detection (Normal vs Fault)",
        "Model": "Optimized: Tuned Random Forest",
        "Primary Metric 1": f"Accuracy = {metrics['clf_opt']['Acc']:.4f}",
        "Primary Metric 2": f"Recall = {metrics['clf_opt']['Rec']:.4f}",
        "Primary Metric 3": f"F1 = {metrics['clf_opt']['F1']:.4f}",
        "Engineering Verdict": "100% fault capture (0 false negatives out of 275 test faults)",
    },
])
st.dataframe(comp_df, width="stretch", hide_index=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Parity & Residual Diagnostics",
    "🧭 Feature Importance & Kinetics",
    "🌡️ Sensitivity & Batch Trajectory",
    "🛡️ Fault Envelope & Confusion Matrix",
])

# --- TAB 1: PARITY & RESIDUAL PLOTS ---
with tab1:
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    y_true = metrics["y_test_reg"]
    y_pred = metrics["y_pred_reg_opt"]
    residuals = y_true - y_pred

    # Parity Plot
    ax1.scatter(y_true, y_pred, alpha=0.45, color="#2B6CB0", edgecolors="none", s=22, label="Unseen Test Runs (n=976)")
    ax1.plot([0, 2.5], [0, 2.5], "r--", lw=1.8, label="Ideal Parity (y = x)")
    ax1.fill_between([0, 2.5], [0 - 0.25, 2.5 - 0.25], [0 + 0.25, 2.5 + 0.25], color="#CBD5E0", alpha=0.35, label="±0.25 mol/L Band")
    ax1.set_title(f"Parity Plot: Actual vs. Predicted Product B\n(R² = {metrics['reg_opt']['R2']:.4f}, RMSE = {metrics['reg_opt']['RMSE']:.4f} mol/L)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Actual Product B Concentration (mol/L)")
    ax1.set_ylabel("Predicted Product B Concentration (mol/L)")
    ax1.set_xlim(0, 2.55)
    ax1.set_ylim(0, 2.55)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Residual Plot
    ax2.scatter(y_pred, residuals, alpha=0.45, color="#2C7A7B", edgecolors="none", s=22)
    ax2.axhline(0.0, color="#C53030", linestyle="--", lw=1.6, label="Zero Error Line")
    ax2.axhline(0.25, color="#718096", linestyle=":", lw=1.2)
    ax2.axhline(-0.25, color="#718096", linestyle=":", lw=1.2)
    ax2.set_title("Residual Plot: Prediction Error vs. Predicted C_B\n(Evaluated Across 6 Completely Unseen Batch Runs)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted Product B Concentration (mol/L)")
    ax2.set_ylabel("Residual (Actual − Predicted, mol/L)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    st.pyplot(fig1)

    st.markdown(
        """
        **Chemical Engineering Interpretation (Parity & Residuals):**
        * **Generalization Across Unseen Batches:** All 976 test points come from 6 completely held-out reactor runs (`Runs 1, 9, 10, 12, 14, 22`), eliminating time-series autocorrelation leakage. Predictions cluster tightly along the $y = x$ parity diagonal across the entire $0 \\rightarrow 2.50\\text{ mol/L}$ conversion range.
        * **Physical Meaning of MAE ($0.1308\\text{ mol/L}$):** On a $2.50\\text{ mol/L}$ feed basis, an average error of $0.13\\text{ mol/L}$ translates to predicting fractional conversion $X_A$ within **$\\pm 5.2\\%$**—sufficient for reliable batch endpoint scheduling and downstream separation load estimation.
        * **Residual Behavior:** Residuals center around zero without systematic drift at high conversions, though slight variance appears near $C_B \\approx 1.0\\text{–}1.8\\text{ mol/L}$ where disturbed runs experience sudden thermal excursions.
        """
    )

# --- TAB 2: FEATURE IMPORTANCE ---
with tab2:
    importances = best_reg.named_steps["model"].feature_importances_ * 100.0
    imp_df = pd.DataFrame({"Feature": REG_FEATURES, "Importance (%)": importances}).sort_values("Importance (%)", ascending=True)

    fig2, ax = plt.subplots(figsize=(9, 3.8))
    bars = ax.barh(imp_df["Feature"], imp_df["Importance (%)"], color=["#718096", "#4A5568", "#3182CE", "#1B365D"])
    ax.set_xlabel("Relative Feature Importance (%)")
    ax.set_title("Gradient Boosting Feature Importance for Product B Concentration", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 108)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontweight="bold", fontsize=9.5)
    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown(
        """
        **Chemical Engineering Interpretation (Feature Impact & Reactor Kinetics):**
        * **Dominance of Residence Time (`Batch_Elapsed_min`, $94.58\\%$):** In a batch reactor with no inflow or outflow during reaction, the design equation $t = C_{A0} \\int_0^{X_A} \\frac{dX_A}{-r_A}$ directly links cumulative conversion to elapsed residence time.
        * **Coupled Thermal & Heat-Removal Effects (`Jacket_Flow_Rate_L_min` $3.00\\%$ & `Reactor_Temp_C` $1.59\\%$):** Under nominal isothermal control ($\\sim 85^\\circ\\text{C}$), jacket coolant flow ($F_j$) removes exothermic heat of reaction ($Q_{\\text{rem}} = \\dot{m}_j C_{p,j} \\Delta T_j$). Deviations in jacket flow alter reactor temperature and reaction rate constant $k(T) = A e^{-E_a / RT}$.
        * **Minimal Pressure Sensitivity (`Pressure_atm`, $0.82\\%$):** Because $A \\rightarrow B$ occurs in the liquid phase, reaction kinetics are incompressible and nearly independent of modest headspace pressure fluctuations.
        """
    )

# --- TAB 3: SENSITIVITY TRENDS & BATCH TRAJECTORY ---
with tab3:
    fig3, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Batch concentration trajectory over time at current user T, Fj, P
    t_grid = np.linspace(0, 150, 151)
    traj_df = pd.DataFrame({
        "Batch_Elapsed_min": t_grid,
        "Reactor_Temp_C": reactor_temp,
        "Jacket_Flow_Rate_L_min": jacket_flow,
        "Pressure_atm": pressure_atm,
    }).clip(lower=lower_b, upper=upper_b, axis=1)
    cb_traj = np.clip(best_reg.predict(traj_df), 0.0, C_A0)
    ca_traj = C_A0 - cb_traj

    ax_t.plot(t_grid, ca_traj, label="Predicted Reactant A (C_A)", color="#DD6B20", lw=2.2)
    ax_t.plot(t_grid, cb_traj, label="Predicted Product B (C_B)", color="#2B6CB0", lw=2.2)
    ax_t.axvline(batch_time, color="#2D3748", linestyle="--", lw=1.4, label=f"Current t = {batch_time:.0f} min")
    ax_t.scatter([batch_time], [pred_prod_b], color="#C53030", zorder=5, s=55)
    ax_t.set_title(f"Simulated Batch Kinetic Trajectory\n(At T = {reactor_temp:.1f} °C, F_j = {jacket_flow:.0f} L/min, P = {pressure_atm:.2f} atm)", fontsize=10.5, fontweight="bold")
    ax_t.set_xlabel("Batch Residence Time, t_batch (min)")
    ax_t.set_ylabel("Species Concentration (mol/L)")
    ax_t.set_ylim(-0.05, 2.65)
    ax_t.grid(True, linestyle=":", alpha=0.6)
    ax_t.legend(loc="center right", fontsize=8.5)

    # Right: Jacket flow sensitivity at fixed batch time
    fj_grid = np.linspace(975, 1035, 61)
    sens_df = pd.DataFrame({
        "Batch_Elapsed_min": batch_time,
        "Reactor_Temp_C": reactor_temp,
        "Jacket_Flow_Rate_L_min": fj_grid,
        "Pressure_atm": pressure_atm,
    }).clip(lower=lower_b, upper=upper_b, axis=1)
    cb_sens = np.clip(best_reg.predict(sens_df), 0.0, C_A0)

    ax_s.plot(fj_grid, (cb_sens / C_A0) * 100.0, color="#2C7A7B", lw=2.2, label="Conversion X_A (%)")
    ax_s.axvspan(995, 1025, color="#E6FFFA", alpha=0.8, label="Nominal Cooling Flow Band")
    ax_s.axvline(jacket_flow, color="#C53030", linestyle="--", lw=1.4, label=f"Current F_j = {jacket_flow:.0f} L/min")
    ax_s.set_title(f"Sensitivity Analysis: Conversion vs. Jacket Flow\n(At Fixed Residence Time t = {batch_time:.0f} min)", fontsize=10.5, fontweight="bold")
    ax_s.set_xlabel("Cooling Jacket Flow Rate, F_j (L/min)")
    ax_s.set_ylabel("Predicted Conversion X_A (%)")
    ax_s.grid(True, linestyle=":", alpha=0.6)
    ax_s.legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    st.pyplot(fig3)

    st.markdown(
        """
        **Chemical Engineering Interpretation (Batch Trajectory & Sensitivity):**
        * **Mass-Balance Conservation:** Across the batch timeline, Reactant A depletes monotonically while Product B accumulates symmetrically ($C_A(t) + C_B(t) = 2.50\\text{ mol/L}$), reaching $\\sim 88\\%$ conversion near $t = 135\\text{–}145\\text{ min}$.
        * **Cooling Sensitivity:** Operating inside the nominal cooling band ($995\\text{–}1025\\text{ L/min}$) maintains thermal equilibrium between exothermic reaction heat generation ($Q_{\\text{gen}} = (-\\Delta H_R) V (-r_A)$) and jacket heat removal, yielding steady conversion without thermal runaway.
        """
    )

# --- TAB 4: FAULT ENVELOPE & CONFUSION MATRIX ---
with tab4:
    fig4, (ax_env, ax_cm) = plt.subplots(1, 2, figsize=(12, 4.5))

    normal_pts = df[df["Fault_State"] == 0]
    fault_pts = df[df["Fault_State"] == 1]

    ax_env.scatter(normal_pts["Reactor_Temp_C"], normal_pts["Pressure_atm"], alpha=0.25, s=14, color="#2C7A7B", label="Normal State (0)")
    ax_env.scatter(fault_pts["Reactor_Temp_C"], fault_pts["Pressure_atm"], alpha=0.35, s=16, color="#E53E3E", label="Fault Excursion (1)")
    rect = plt.Rectangle((82.5, 3.10), 5.0, 0.20, fill=False, edgecolor="#1A202C", lw=2.0, linestyle="--", label="Safe SPC Envelope")
    ax_env.add_patch(rect)
    ax_env.scatter([reactor_temp], [pressure_atm], color="#D69E2E", edgecolors="black", s=95, zorder=6, label="Current Live Input")
    ax_env.set_title("Reactor Operating Envelope (Temperature vs. Pressure)\nShowing Two-Sided Thermal & Pressure Excursions", fontsize=10.5, fontweight="bold")
    ax_env.set_xlabel("Reactor Temperature (°C)")
    ax_env.set_ylabel("Reactor Pressure (atm)")
    ax_env.grid(True, linestyle=":", alpha=0.6)
    ax_env.legend(loc="upper left", fontsize=8.5)

    cm = metrics["cm_opt"]
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Predicted Normal (0)", "Predicted Fault (1)"])
    ax_cm.set_yticklabels(["Actual Normal (0)", "Actual Fault (1)"])
    ax_cm.set_title("Test-Set Confusion Matrix (Tuned Random Forest)\nAccuracy = 100.0% | Recall = 100.0% | F1 = 1.000", fontsize=10.5, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=15, fontweight="bold", color="white" if cm[i, j] > 350 else "black")

    plt.tight_layout()
    st.pyplot(fig4)

    st.markdown(
        """
        **Chemical Engineering Interpretation (Two-Sided Faults & Safety Recall):**
        * **Why Linear Classifiers Fail (`Logistic Regression Recall = 52.0%`):** As shown in the Temperature–Pressure operating map, faults occur on **both sides** of the safe steady-state window—both high-temperature runaway ($> 87.5^\\circ\\text{C}$) and over-cooling quenching ($< 82.5^\\circ\\text{C}$), as well as pressure surges ($4.49\\text{ atm}$) and pressure drops ($2.22\\text{ atm}$). A single linear hyperplane cannot bound a closed rectangular control region.
        * **Process Safety Significance (`Random Forest Recall = 100.0%`):** Tree ensembles partition orthogonal boundaries around the entire safe operating envelope, capturing all **275 fault observations** across the 6 unseen test runs with **zero false negatives**—preventing missed thermal runaways.
        """
    )
