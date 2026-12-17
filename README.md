---
title: Batch Chemical Reactor ML Digital Twin & Fault Monitor
emoji: ⚗️
colorFrom: blue
colorTo: teal
sdk: streamlit
app_file: app.py
pinned: false
---

# Batch Chemical Reactor Performance Prediction, Fault Detection & Optimization (Stage 3)

End-to-end machine learning web application for an unsteady-state liquid-phase batch chemical reactor ($A \rightarrow B$, $C_{A0} = 2.50\text{ mol/L}$).

## Run locally on Windows

From the project folder in PowerShell, install the dependencies and start the app using its project-local Python environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

This uses the project interpreter directly, so it does not depend on the global `python` command being available on `PATH`.
Run the app with Streamlit rather than `python app.py`; running it as a plain Python script can produce `missing ScriptRunContext` warnings because no Streamlit app session is active.

## Features
1. **Live Yield & Conversion Soft-Sensor:** Real-time Product B concentration ($C_B$) and fractional conversion ($X_A$) prediction using a tuned Gradient Boosting Regressor ($R^2 = 0.8966$).
2. **Real-Time Safety & Fault Monitoring:** Tuned Random Forest Classifier ($100\%$ Recall) detecting thermal runaway, over-cooling, jacket flow, and pressure excursions.
3. **Safe Setpoint Optimization:** Differential Evolution optimizer constrained within isothermal and pressure safety limits.
4. **Engineering Diagnostics:** Parity plot, residual plot, feature importance, kinetic trajectories, and operating envelope analysis.
