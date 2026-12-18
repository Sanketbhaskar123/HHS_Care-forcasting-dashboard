import math
import os
import pickle
import plotly.graph_objects as go 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Healthcare Data Analisis", layout="wide")
st.title("Healthcare Data Analysis")
st.sidebar.header("Upload your CSV data")

file_path = "healthcare datasets.csv"
model_dir = "./saved_models/"
scaler_path = "./saved_scaling/scaler.pkl"

HHS = "Children in HHS Care"
TRANSFER = "Children transferred out of CBP custody"
DISCHARGE = "Children discharged from HHS Care"

model_names = [
    "RandomForestRegressor",
    "LinearRegression",
    "Ridge",
    "Lasso",
    "DecisionTreeRegressor",
    "SVR",
]

# data and features

@st.cache_data
def load_data(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df = df.dropna().copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%B %d, %Y")
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    for c in df.columns:
        if c != "Date":
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    return df.dropna().reset_index(drop=True)

def make_features(df):
    f = df.copy()
    f["t-1"] = f[HHS].shift(1)
    f["t-7"] = f[HHS].shift(7)
    f["t-14"] = f[HHS].shift(14)
    for w in [7, 14]:
        f[f"roll_mean_{w}"] = f[HHS].rolling(w).mean()
        f[f"roll_var_{w}"] = f[HHS].rolling(w).var()
    f["net_pressure"] = f[TRANSFER] - f[DISCHARGE]
    f["day of week"] = f["Date"].dt.day_of_week
    f["month"] = f["Date"].dt.month
    return f 

@st.cache_data
def load_artifacts():
    with open(scaler_path, "rb") as fh:
        scaler = pickle.load(fh)

    models = {}

    for name in model_names:    
        p = os.path.join(model_dir, f"{name}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                models[name] = pickle.load(fh)

    return scaler,models

def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

@st.cache_data
def evaluate_models(_models, _scaler, X_test, y_test):
    rows, preds = [], {}
    Xs = _scaler.transform(X_test)
    for name,m in _models.items():
        p = m.predict(Xs)
        preds[name] = p 
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, p),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, p))),
            "MAPE %": mape(y_test, p),
            "R2": r2_score(y_test, p),

        })
    return pd.DataFrame(rows).set_index("Model"), preds

# rolling forcast

def recursive_forecast(model, scaler, cols, df, horizon, t_mult, d_mult):
    base = df.tail(7)
    raw_cols = [c for c in df.columns if c not in ("Date", HHS)]
    future = {c: float(base[c].mean()) for c in raw_cols}
    future[TRANSFER] = float(base[TRANSFER].mean()) * t_mult
    future[DISCHARGE] = float(base[DISCHARGE].mean()) * d_mult

    hist = df.copy()
    out = []
    for _ in range(horizon):
        next_date = hist["Date"].iloc[-1] + pd.Timedelta(days=1)
        row = {"Date": next_date, HHS: float(hist[HHS].iloc[-1]), **future}
        window = pd.concat([hist.tail(30), pd.DataFrame([row])], ignore_index=True)
        feats = make_features(window).iloc[[-1]][cols]
        yhat = float(model.predict(scaler.transform(feats))[0])
        row[HHS] = yhat
        hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
        out.append((next_date, yhat))
    return pd.DataFrame(out, columns=["Date", "Forecast"])

def add_intervals(fc, sigma, ci_level, capacity):
    z = norm.ppf(0.5 + ci_level / 200)
    h = np.arange(1, len(fc) + 1)
    spread = sigma * np.sqrt(h)
    fc = fc.copy()
    fc["Lower"] = np.maximum(fc["Forecast"] - z *spread, 0)
    fc["Upper"] = fc["Forecast"] + z * spread
    fc["Breach probability"] = norm.sf((capacity - fc["Forecast"]) / spread)
    fc["Horizon (days)"] = h 
    return fc      

#data loading

if not os.path.exists(file_path):
    st.error(f"Could not find{file_path}")
    st.stop()

if not os.path.exists(scaler_path):
    st.error(f"Could not file this {scaler_path} scaler path. Run the save model cells in the notebook first")
    st.stop()

df = load_data(file_path)
scaler, models = load_artifacts()
if not models:
    st.error(f" no model file name found{model_dir}.")
    st.stop()

feature_cols = list(scaler.feature_names_in_)
features = make_features(df)
X_all = features.drop(columns=[HHS, "Date"]).dropna()
y_all = features.loc[X_all.index, HHS]
X_all = X_all[feature_cols]

split = len(X_all) - math.ceil(len(X_all) * 0.2)
X_test, y_test = X_all.iloc[split:], y_all.iloc[split:]
test_dates = features.loc[X_test.index, "Date"]

metrics_df, test_preds = evaluate_models(models, scaler, X_test, y_test)

# control panel

st.sidebar.title("Controls")
model_name = st.sidebar.selectbox(
    "Model", [m for m in model_names if m in models], help="toggle between the trained models."
)
horizon = st.sidebar.select_slider("Forecast horizon(days)", options=[7,14], value=14)
ci_level= st.sidebar.select_slider("Confidence interval (%)", options=[80,90], value=90)

st.sidebar.subheader("Scenario")
t_mult = st.sidebar.slider(
    "Transfer into HHS(x recent average)", 0.05, 0.5, 1.0, 1.5, help="Children transfer out of CBP custody per Day, relative to the last 7 Days",
)
d_mult = st.sidebar.slider(
    "Discharge into HHS(x recent average)", 0.05, 0.5, 1.0, 1.5, help="Children Discharge from HHS per day, relative to the last 7 Days"
)

latest = float(df[HHS].iloc[-1])
capacity = st.sidebar.number_input(
    "Capacity (Children)",
    min_value=0,
    value = int(round(float(df[HHS].max()) * 1.05, -1)),
    step=50,
    help="Used for the capacity-breach probability",
)

# Forecast 

model = models[model_name   ]
resid_sigma = max(float(np.std(y_test.values - test_preds[model_name])), 1.0)

fc_scn = add_intervals(
    recursive_forecast(model, scaler, feature_cols, df, horizon, t_mult, d_mult), resid_sigma, ci_level, capacity,
)

fc_base = add_intervals(
    recursive_forecast(model, scaler, feature_cols, df, horizon, 1.0, 1.0), resid_sigma, ci_level, capacity,     
)

 # Header and KPIs

st.title("Predictive forecast of the care load and placement Demand")
st.caption("Children in HHS care, Daily forecast and capacity level")

end_val = float(fc_scn["Forecast"].iloc[-1])
breach_days = fc_scn.loc[fc_scn["Breach probability"] >= 0.5, "Horizon (days)"]
lead = f"{int(breach_days.iloc[0])} days" if len(breach_days) else "No surge"
stability = 100 * (1 - float(np.mean(np.abs(np.diff(fc_scn["Forecast"]))) / max(latest, 1)))

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Children in HHS care (latest)", f"{latest:,.0f}")
k2.metric(f"Forecast in {horizon} days", f"{end_val:,.0f}", f"{end_val - latest:+,.0f}")
k3.metric("Forecast accuracy (test)", f"{100 - metrics_df.loc[model_name, "MAPE %"]:.1f}%")
k4.metric(f"Max breach probability", f"{fc_scn["Breach probability"].max():.0%}")
k5.metric("Surge lead time", lead, help="First day the breach probability reaches 50%")

tab_fc, tab_scn, tab_models, tab_flow, tab_data = st.tabs(
    ["Forecast", "Scenario comparison", "Model comparison", "Discharge & flow", "Data"]
)

# Forecast tabs

with tab_fc:
    hist_n = st.slider("History to show (days)", 30, min(365, len(df)), 90, key="hist_n")
    hist = df.tail(hist_n)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist[HHS], name="Actual", line=dict(color="#1fc263")))
    fig.add_trace(go.Scatter(x=fc_scn["Date"], y=fc_scn["Upper"], line=dict(width=0),
                         showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc_scn["Date"], y=fc_scn["Lower"], fill="tonexty",
                         line=dict(width=0), name=f"{ci_level}% interval"))
    fig.add_trace(go.Scatter(x=fc_scn["Date"], y=fc_scn["Forecast"], name="Forecast", 
                             line=dict(color="#1cc470", dash="dash")))
    fig.add_hline(y=capacity, line_dash="dot", line_color="red", annotation_text="Capacity")
    fig.update_layout(height=450, yaxis_title="Children in HHS care", xaxis_title="Date",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig)

    st.subheader("Forecast table")
    show = fc_scn[["Date", "Forecast", "Lower", "Upper", "Breach probability"]].copy()
    st.dataframe(
        show.style.format({"forecast": "{:,.0f}", "lower": "{:,.0f}", "upper": "{:,.0f}",
                           "breach probability": "{:.0%}"}),
                            hide_index=True,
    )
    st .download_button("Download forecast CSV", fc_scn.to_csv(index=False).encode(),
                        "HHS_forecast.csv", "text/csv")
    st.caption(
        "Intervals use the selected model's test-set residual spread, widened by the square root of the horizon " \
        "They are an approximation, not a model based prediction interval"
    )

# Scenario comparison 

with tab_scn:
    st.write(
        f"Baseline (recent average) Vs your scenario"
        f"transfers x {t_mult:.2f}, Discharge x {d_mult:.2f}"
    ) 
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df.tail(30)["Date"], y=df.tail(30)[HHS], name="Actual",
                              line=dict(color="#1f88c4")))
    fig2.add_trace(go.Scatter(x=fc_base["Date"], y=fc_base["Forecast"], name="Baseline",
                              line=dict(color="gray", dash="dash")))
    fig2.add_trace(go.Scatter(x=fc_scn["Date"], y=fc_scn["Forecast"], name="Scenario",
                              line=dict(color="#d62827", dash="dash")))
    fig2.add_hline(y=capacity, line_dash="dot", line_color="red", annotation_text="Capacity")
    fig2.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                       legend=dict(orientation="h"), yaxis_title="Children in HHS care")
    st.plotly_chart(fig2)

    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline at end of horizon", f"{fc_base["Forecast"].iloc[-1]:,.0f}")
    c2.metric("Scenario at end of horizon", f"{end_val:,.0f}")
    c3.metric("Difference", f"{end_val - fc_base["Forecast"].iloc[-1]:+,.0f}")

# Model Comparison

with tab_models:
    st.subheader("Test set performance (time ordered 80/20 split)")
    st.dataframe(
        metrics_df.sort_values("RMSE").style.format(
            {"MAE": "{:,.1f}", "RMSE": "{:,.1f}", "MAPE %": "{:,.2f}", "R2": "{:,.3f}"}
        )
    )

    bar = go.Figure(go.Bar(x=metrics_df.index, y=metrics_df["RMSE"], marker_color="#a9d301"))
    bar.update_layout(height=320, yaxis_title="RMSE", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(bar)

    st.subheader(f"Actual Vs Predicted: {model_name}")
    ap = go.Figure()
    ap.add_trace(go.Scatter(x=test_dates, y=y_test, name="Actual"))
    ap.add_trace(go.Scatter(x=test_dates, y=test_preds[model_name], name="Predicted",
                            line=dict(dash="dash")))
    ap.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                     legend=dict(orientation="h"))
    st.plotly_chart(ap)

    if hasattr(model, "feature_importance_"):
        imp = pd.Series(model.feature_importance_, index=feature_cols).sort_values()
        fi = go.Figure(go.bar(x=imp.values, y=imp.index, orientation="h", marker_color="orange"))
        fi.update_layout(height=400, title="feature importance",
                         margin=dict(l=0, r=10, t=40, b=10))
        st.plotly_chart(fi)

# Discharge and flow

with tab_flow:
    recent = df.tail(7)
    avg_in = float(recent[TRANSFER].mean())
    avg_out = float(recent[DISCHARGE].mean())
    net = avg_in - avg_out

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Average daily transfer in (7d)", f"{avg_in:,.0f}")
    f2.metric("Average daily Discharge (7d)", f"{avg_out:,.0f}")
    f3.metric("Net daily change", f"{net:+,.0f}")
    if net > 0:
        f4.metric("Days to capacity at this rate", f"{max((capacity - latest) / net, 0):,.0f}")
    else:
        f4.metric("Days to capacity at this rate", "not rising")

    st.write(
        "Discharge needed per day to hold load care flat:"
        f"**{avg_in:,.0f}** (current average is {avg_out:,.0f})"
    )
    n = st.slider("Days to show ", 30, min(365, len(df)), 90, key="flow_n")
    d = df.tail(n)
    we = go.Figure()
    we.add_trace(go.Scatter(x=d["Date"], y=d[TRANSFER], name="transfers in "))
    we.add_trace(go.Scatter(x=d["Date"], y=d[DISCHARGE], name="Discharges"))
    we.add_trace(go.Scatter(x=d["Date"], y=d[TRANSFER] - d[DISCHARGE], name="Net pressure", 
                            marker_color="#009491"))
    we.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                     legend=dict(orientation="h"), yaxis_title="Children per day")
    st.plotly_chart(we)

# data 

with tab_data:
    st.dataframe(df.sort_values("Date", ascending=False), hide_index=True)
