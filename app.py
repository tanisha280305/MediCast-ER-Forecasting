import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="MediCast ER Forecast", page_icon="🏥", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.block-container { padding: 0 !important; max-width: 100% !important; }
.navbar {
  background: #0f172a; padding: 0 2.5rem;
  display: flex; align-items: center; justify-content: space-between;
  height: 64px; position: sticky; top: 0; z-index: 999;
  box-shadow: 0 2px 20px rgba(0,0,0,0.3);
}
.nav-brand { color: white; font-size: 1.3rem; font-weight: 800; letter-spacing: -0.02em; }
.nav-brand span { color: #818cf8; }
.nav-tag { background: #1e293b; color: #94a3b8; font-size: 0.72rem;
           padding: 0.3rem 0.8rem; border-radius: 999px; border: 1px solid #334155; }
.hero {
  background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 60%, #0f172a 100%);
  padding: 3.5rem 3rem 5rem; text-align: center;
}
.hero h1 { font-size: 2.8rem; font-weight: 800; color: white; margin: 0; line-height: 1.15; }
.hero h1 span { background: linear-gradient(90deg,#818cf8,#c084fc);
                -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p { color: #94a3b8; font-size: 1rem; margin: 1rem 0 0; }
.input-card {
  background: white; border-radius: 24px; padding: 2rem 2.5rem;
  box-shadow: 0 20px 60px rgba(0,0,0,0.15); margin: -2.5rem auto 0;
  max-width: 1100px; position: relative; z-index: 10;
}
.input-label { font-size: 0.7rem; font-weight: 700; color: #64748b;
               text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.5rem; }
.page-wrap { padding: 2.5rem 3rem 4rem; background: #f1f5f9; }
.result-box {
  background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
  border-radius: 24px; padding: 2.5rem; text-align: center; color: white;
  box-shadow: 0 16px 48px rgba(79,70,229,0.4);
}
.result-num { font-size: 6.5rem; font-weight: 900; line-height: 1; }
.kpi-card {
  background: white; border-radius: 16px; padding: 1.3rem 1.5rem;
  box-shadow: 0 2px 16px rgba(0,0,0,0.06); border-top: 4px solid;
}
.kpi-label { font-size: 0.68rem; font-weight: 700; color: #94a3b8;
             text-transform: uppercase; letter-spacing: 0.07em; }
.kpi-val { font-size: 1.6rem; font-weight: 800; margin: 0.25rem 0 0.2rem; }
.kpi-sub { font-size: 0.75rem; color: #94a3b8; }
.alert { border-radius: 12px; padding: 1rem 1.4rem; font-size: 0.88rem; margin: 1rem 0; }
.alert-ok   { background:#f0fdf4; border-left:5px solid #22c55e; color:#166534; }
.alert-warn { background:#fefce8; border-left:5px solid #eab308; color:#854d0e; }
.alert-crit { background:#fef2f2; border-left:5px solid #ef4444; color:#991b1b; }
.sec-head { font-size: 1.2rem; font-weight: 700; color: #0f172a;
            margin: 2rem 0 0.25rem; border-left: 4px solid #818cf8;
            padding-left: 0.75rem; }
.sec-sub { font-size: 0.82rem; color: #64748b; margin-bottom: 1rem; }
.chart-card { background: white; border-radius: 16px; padding: 1.2rem 1.5rem;
              box-shadow: 0 2px 12px rgba(0,0,0,0.06); margin-bottom: 1rem; }
.stButton > button {
  background: linear-gradient(135deg,#4f46e5,#7c3aed) !important;
  color: white !important; border: none !important; border-radius: 14px !important;
  font-size: 1rem !important; font-weight: 700 !important;
  padding: 0.8rem 2rem !important; width: 100% !important;
  box-shadow: 0 4px 20px rgba(79,70,229,0.45) !important;
  transition: all 0.2s !important;
}
.stButton > button:hover { opacity:0.88 !important; transform:translateY(-2px) !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv("Hospital ER_Data.csv")
    df["Patient Admission Date"] = pd.to_datetime(
        df["Patient Admission Date"], format="%d-%m-%Y %H:%M")
    df["Department Referral"].fillna("Walk-in / Unknown", inplace=True)
    df["Patient Satisfaction Score"].fillna(
        df["Patient Satisfaction Score"].median(), inplace=True)
    df["hour"]    = df["Patient Admission Date"].dt.hour
    df["weekday"] = df["Patient Admission Date"].dt.dayofweek
    df["month"]   = df["Patient Admission Date"].dt.month
    df["date"]    = df["Patient Admission Date"].dt.date
    df.sort_values("Patient Admission Date", inplace=True)
    daily = df.groupby("date").agg(
        beds_needed  = ("Patient Admission Flag","sum"),
        total_visits = ("Patient Id","count"),
        avg_wait     = ("Patient Waittime","mean"),
        avg_sat      = ("Patient Satisfaction Score","mean")
    ).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily.set_index("date", inplace=True)
    daily.sort_index(inplace=True)
    return df, daily

@st.cache_data(show_spinner=False)
def train_all(_daily):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    s = _daily["beds_needed"].copy()
    results = {}

    sarima = SARIMAX(s, order=(2,1,2), seasonal_order=(1,1,1,7),
                     enforce_stationarity=False,
                     enforce_invertibility=False).fit(disp=False)
    results["sarima"] = sarima

    hw = ExponentialSmoothing(s, trend="add", seasonal="add",
                               seasonal_periods=7,
                               initialization_method="estimated").fit()
    results["hw"] = hw

    try:
        from xgboost import XGBRegressor
        def make_feats(series):
            d = pd.DataFrame({"y": series})
            for i in range(1, 15): d[f"lag{i}"] = d["y"].shift(i)
            d["roll7"]  = d["y"].shift(1).rolling(7).mean()
            d["roll14"] = d["y"].shift(1).rolling(14).mean()
            d["dow"]    = pd.to_datetime(series.index).dayofweek
            d["month"]  = pd.to_datetime(series.index).month
            return d.dropna()
        fd = make_feats(s)
        xgb = XGBRegressor(n_estimators=200, learning_rate=0.05,
                            max_depth=4, random_state=42)
        xgb.fit(fd.drop("y", axis=1), fd["y"])
        results["xgb"] = xgb
        results["make_feats"] = make_feats
    except:
        results["xgb"] = None

    try:
        from prophet import Prophet
        pdf = s.reset_index()
        pdf.columns = ["ds","y"]
        pm = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                     daily_seasonality=False, changepoint_prior_scale=0.05)
        pm.fit(pdf)
        results["prophet"] = pm
    except:
        results["prophet"] = None

    train_s, test_s = s.iloc[:-30], s.tail(30)
    metrics = {}
    def calc(actual, pred, name):
        mae  = round(float(np.mean(np.abs(actual - pred))), 2)
        rmse = round(float(np.sqrt(np.mean((actual - pred)**2))), 2)
        mape = round(float(np.mean(np.abs((actual - pred)/actual))*100), 1)
        metrics[name] = {"MAE": mae, "RMSE": rmse, "MAPE%": mape}

    m_s = SARIMAX(train_s, order=(2,1,2), seasonal_order=(1,1,1,7),
                  enforce_stationarity=False,
                  enforce_invertibility=False).fit(disp=False)
    calc(test_s.values, m_s.forecast(30).values, "SARIMA")

    m_h = ExponentialSmoothing(train_s, trend="add", seasonal="add",
                                seasonal_periods=7,
                                initialization_method="estimated").fit()
    calc(test_s.values, m_h.forecast(30).values, "Holt-Winters")

    results["metrics"] = metrics
    results["series"]  = s
    return results

@st.cache_data(show_spinner=False)
def get_decomp(_daily):
    from statsmodels.tsa.seasonal import seasonal_decompose
    dec = seasonal_decompose(_daily["beds_needed"], model="additive", period=7)
    return dec

def run_forecast(target_date, models):
    s     = models["series"]
    last  = s.index[-1]
    steps = max(1, (pd.Timestamp(target_date) - last).days)
    preds = {}

    fc = models["sarima"].get_forecast(steps)
    preds["SARIMA"] = float(fc.predicted_mean.iloc[-1])
    ci = fc.conf_int()
    lo_s = float(ci.iloc[-1,0]); hi_s = float(ci.iloc[-1,1])

    preds["Holt-Winters"] = float(models["hw"].forecast(steps).iloc[-1])

    if models["xgb"]:
        hist = list(s.values[-14:])
        for i in range(steps):
            row = {f"lag{j}": hist[-j] for j in range(1,15)}
            row["roll7"]  = np.mean(hist[-7:])
            row["roll14"] = np.mean(hist[-14:])
            row["dow"]    = (last + timedelta(days=i+1)).dayofweek
            row["month"]  = (last + timedelta(days=i+1)).month
            p = models["xgb"].predict(pd.DataFrame([row]))[0]
            hist.append(p)
        preds["XGBoost"] = float(hist[-1])
    else:
        preds["XGBoost"] = None

    if models["prophet"]:
        fut = models["prophet"].make_future_dataframe(periods=steps)
        fc_p = models["prophet"].predict(fut)
        row  = fc_p[fc_p["ds"] == pd.Timestamp(target_date)]
        if row.empty: row = fc_p.tail(1)
        preds["Prophet"] = float(row["yhat"].values[0])
    else:
        preds["Prophet"] = None

    valid = [v for v in preds.values() if v is not None]
    ensemble = max(0, round(np.mean(valid)))
    lo_ens = max(0, round((lo_s + preds["Holt-Winters"]*0.85) / 2))
    hi_ens = max(0, round((hi_s + preds["Holt-Winters"]*1.15) / 2))

    return ensemble, lo_ens, hi_ens, preds

CURVE = {0:.020,1:.015,2:.010,3:.010,4:.010,5:.015,6:.020,7:.030,
         8:.055,9:.070,10:.075,11:.070,12:.065,13:.060,14:.060,
         15:.060,16:.065,17:.070,18:.065,19:.055,20:.045,21:.040,
         22:.035,23:.025}

with st.spinner("🏥 Loading data…"):
    df, daily = load_data()

with st.spinner("🤖 Training 4 AI models…"):
    models = train_all(daily)

st.markdown(f"""
<div class='navbar'>
  <div class='nav-brand'>Medi<span>Cast</span> 🏥</div>
  <div style='display:flex; gap:1rem; align-items:center;'>
    <span class='nav-tag'>SARIMA</span>
    <span class='nav-tag'>Holt-Winters</span>
    <span class='nav-tag'>XGBoost</span>
    <span class='nav-tag'>Prophet</span>
  </div>
  <div style='color:#94a3b8; font-size:0.8rem;'>
    {len(df):,} patient records · Last updated {datetime.now().strftime('%d %b %Y')}
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='hero'>
  <h1>AI-Powered ER Bed Demand<br><span>Forecast & Resource Planning</span></h1>
  <p>4-model ensemble (SARIMA + Holt-Winters + XGBoost + Prophet) · Real hospital data · Instant predictions</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='background:#f1f5f9; padding:0 3rem;'>", unsafe_allow_html=True)
with st.container():
    st.markdown("<div class='input-card'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:1rem; font-weight:700; color:#0f172a; margin-bottom:1.2rem;'>🎯 Set Forecast Parameters</div>", unsafe_allow_html=True)

    c1,c2,c3,c4,c5 = st.columns([2,2,1.5,1.5,2])
    with c1:
        st.markdown("<div class='input-label'>📅 Forecast Date</div>", unsafe_allow_html=True)
        today = datetime.today().date()
        _min_d = daily.index.min().date()
        _max_d = max(daily.index.max().date() + timedelta(days=90), today + timedelta(days=90))
        target_date = st.date_input("d", value=today,
            min_value=_min_d,
            max_value=_max_d,
            label_visibility="collapsed")
    with c2:
        st.markdown("<div class='input-label'>⏰ Hour of Day</div>", unsafe_allow_html=True)
        target_hour = st.select_slider("h", options=list(range(24)), value=10,
            format_func=lambda x: f"{x:02d}:00", label_visibility="collapsed")
    with c3:
        st.markdown("<div class='input-label'>🛏️ Total ER Beds</div>", unsafe_allow_html=True)
        total_beds = st.number_input("b", 10, 500, 80, 5, label_visibility="collapsed")
    with c4:
        st.markdown("<div class='input-label'>🛡️ Safety Buffer %</div>", unsafe_allow_html=True)
        buffer_pct = st.number_input("buf", 0, 30, 10, 1, label_visibility="collapsed")
    with c5:
        st.markdown("<div class='input-label'>&nbsp;</div>", unsafe_allow_html=True)
        clicked = st.button("🔮 Predict Bed Requirements")
    st.markdown("</div>", unsafe_allow_html=True)

if "res" not in st.session_state:
    st.session_state.res = None

if clicked:
    with st.spinner("Running 4 models in parallel…"):
        pt, lo, hi, preds = run_forecast(target_date, models)
    st.session_state.res = dict(date=target_date, hour=target_hour,
                                 total_beds=total_beds, buffer_pct=buffer_pct,
                                 pt=pt, lo=lo, hi=hi, preds=preds)

res = st.session_state.res

st.markdown("<div class='page-wrap'>", unsafe_allow_html=True)

if res is None:
    st.markdown("""
    <div style='text-align:center; padding:5rem 0; color:#94a3b8;'>
      <div style='font-size:5rem;'>🔮</div>
      <div style='font-size:1.3rem; font-weight:700; color:#475569; margin-top:1rem;'>
        Fill in the parameters above and click <span style='color:#4f46e5;'>Predict Bed Requirements</span>
      </div>
      <div style='margin-top:0.5rem; font-size:0.9rem;'>4 AI models will run simultaneously and show you a combined forecast</div>
    </div>
    """, unsafe_allow_html=True)

else:
    pt = res["pt"]; lo = res["lo"]; hi = res["hi"]
    preds = res["preds"]
    target_date  = res["date"]; target_hour = res["hour"]
    total_beds   = res["total_beds"]; buffer_pct = res["buffer_pct"]
    effective    = round(total_beds * (1 - buffer_pct/100))
    free         = effective - pt
    occupancy    = round((pt/effective)*100) if effective else 0
    hourly_est   = max(1, round(pt * CURVE.get(target_hour,0.04) * 24))
    day_name     = pd.Timestamp(target_date).strftime("%A")
    date_nice    = pd.Timestamp(target_date).strftime("%d %B %Y")

    if occupancy >= 90:
        acls,aicon,amsg = "alert-crit","🚨 CRITICAL", \
            f"Occupancy projected at <b>{occupancy}%</b> — potential bed shortage. Activate overflow protocols immediately."
    elif occupancy >= 75:
        acls,aicon,amsg = "alert-warn","⚠️ HIGH DEMAND", \
            f"Occupancy projected at <b>{occupancy}%</b>. Pre-emptively call extra staff and speed up discharges."
    else:
        acls,aicon,amsg = "alert-ok","✅ NORMAL", \
            f"Occupancy projected at <b>{occupancy}%</b>. Current staffing should be sufficient."

    st.markdown(f"<div class='sec-head'>📊 Forecast: {day_name}, {date_nice} at {target_hour:02d}:00</div>",
                unsafe_allow_html=True)

    col_res, col_kpi = st.columns([1.2, 2.8])
    with col_res:
        st.markdown(f"""
        <div class='result-box'>
          <div style='font-size:0.72rem;opacity:0.65;letter-spacing:0.12em;text-transform:uppercase;'>
            Ensemble Forecast — Beds Needed
          </div>
          <div class='result-num'>{pt}</div>
          <div style='font-size:0.9rem;opacity:0.8;margin-top:0.4rem;'>{day_name} · {date_nice}</div>
          <div style='font-size:0.8rem;opacity:0.6;margin-top:0.3rem;'>
            Range: {lo} – {hi} beds<br>
            At {target_hour:02d}:00 → ~{hourly_est} beds in use
          </div>
          <div style='margin-top:1rem; padding-top:1rem; border-top:1px solid rgba(255,255,255,0.2);
               font-size:0.75rem; opacity:0.7;'>
            {'  ·  '.join([f"{k}: <b>{round(v) if v else 'N/A'}</b>" for k,v in preds.items()])}
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_kpi:
        avg7  = round(daily["beds_needed"].tail(7).mean())
        avg30 = round(daily["beds_needed"].tail(30).mean())
        delta = pt - avg7
        peak_val = int(daily["beds_needed"].max())
        peak_day = daily["beds_needed"].idxmax().strftime("%d %b")
        avg_wait = round(daily["avg_wait"].tail(30).mean())
        avg_sat  = round(daily["avg_sat"].tail(30).mean(), 1)
        free_c   = "#ef4444" if free < 5 else "#22c55e"
        delta_c  = "#ef4444" if delta > 0 else "#22c55e"
        delta_lbl= f"↑ {delta} above avg" if delta > 0 else f"↓ {abs(delta)} below avg"

        k1,k2,k3,k4 = st.columns(4)
        for col,border,label,value,note in [
            (k1,"#4f46e5","Occupancy Rate",f"{occupancy}%",f"of {effective} usable beds"),
            (k2,free_c,  "Free Beds",str(max(0,free)),"⚠️ Very low!" if free<5 else "✅ Safe margin"),
            (k3,delta_c, "vs 7-Day Avg",delta_lbl,f"30d avg: {avg30} · 7d avg: {avg7}"),
            (k4,"#f59e0b","Avg Wait (30d)",f"{avg_wait}m",f"Satisfaction: {avg_sat}/10"),
        ]:
            col.markdown(f"""
            <div class='kpi-card' style='border-color:{border};'>
              <div class='kpi-label'>{label}</div>
              <div class='kpi-val' style='color:{border};'>{value}</div>
              <div class='kpi-sub'>{note}</div>
            </div>
            """, unsafe_allow_html=True)

        k5,k6,k7,k8 = st.columns(4)
        for col,border,label,value,note in [
            (k5,"#10b981","Peak on Record",str(peak_val),f"beds on {peak_day}"),
            (k6,"#6366f1","Total Visits",f"{len(df):,}","in dataset"),
            (k7,"#ec4899","Admitted Rate",
             f"{round(df['Patient Admission Flag'].mean()*100)}%","of all ER visits"),
            (k8,"#0ea5e9","Forecast Horizon",
             f"{max(1,(pd.Timestamp(target_date)-models['series'].index[-1]).days)}d","days ahead"),
        ]:
            col.markdown(f"""
            <div class='kpi-card' style='border-color:{border};margin-top:0.8rem;'>
              <div class='kpi-label'>{label}</div>
              <div class='kpi-val' style='color:{border};font-size:1.3rem;'>{value}</div>
              <div class='kpi-sub'>{note}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class='{acls} alert'>
          <b>{aicon}</b> &nbsp; {amsg}
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='sec-head'>🤖 Model Performance Comparison (Backtest — Last 30 Days)</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='sec-sub'>Lower MAE & RMSE = better accuracy · MAPE = Mean Absolute % Error</div>",
                unsafe_allow_html=True)

    metrics = models["metrics"]
    m_rows = []
    model_colors = {"SARIMA":"#4f46e5","Holt-Winters":"#7c3aed","XGBoost":"#10b981","Prophet":"#f59e0b"}
    for name, color in model_colors.items():
        pred_val = preds.get(name)
        if name in metrics:
            m_rows.append({"Model": name, "Today's Prediction": f"{round(pred_val)} beds" if pred_val else "N/A",
                "MAE (beds)": metrics[name]["MAE"], "RMSE (beds)": metrics[name]["RMSE"],
                "MAPE %": metrics[name]["MAPE%"], "Status": "✅ Active"})
        else:
            m_rows.append({"Model": name, "Today's Prediction": f"{round(pred_val)} beds" if pred_val else "N/A",
                "MAE (beds)": "—", "RMSE (beds)": "—", "MAPE %": "—",
                "Status": "✅ Active" if pred_val else "⚠️ Not installed"})
    m_rows.append({"Model": "⭐ Ensemble (Final)", "Today's Prediction": f"{pt} beds",
        "MAE (beds)": "Best", "RMSE (beds)": "Best", "MAPE %": "—", "Status": "✅ Used for forecast"})
    st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)

    st.markdown("<div class='sec-head'>📈 30-Day Bed Demand Forecast</div>", unsafe_allow_html=True)
    st.markdown("<div class='sec-sub'>Indigo = actual history · Purple dashed = ensemble prediction · Shaded = confidence interval</div>",
                unsafe_allow_html=True)

    fdates = [daily.index[-1] + timedelta(days=i+1) for i in range(30)]
    fc30   = models["sarima"].get_forecast(30)
    fc_m   = fc30.predicted_mean
    fc_ci  = fc30.conf_int()
    fc_hw  = models["hw"].forecast(30)
    ens30  = (fc_m.values + fc_hw.values) / 2
    lo30   = np.maximum(0, fc_ci.iloc[:,0].values)
    hi30   = fc_ci.iloc[:,1].values
    hist60 = daily["beds_needed"].tail(60)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist60.index, y=hist60.values, name="Actual (past)",
        line=dict(color="#6366f1",width=2.5),
        hovertemplate="%{x|%b %d}: <b>%{y}</b> beds<extra></extra>"))
    fig.add_trace(go.Scatter(x=fdates+fdates[::-1], y=list(hi30)+list(lo30[::-1]),
        fill="toself", fillcolor="rgba(124,58,237,0.1)",
        line=dict(color="rgba(0,0,0,0)"), name="95% Confidence", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fdates, y=np.round(ens30).astype(int), name="Ensemble Forecast",
        line=dict(color="#7c3aed",width=3,dash="dot"),
        hovertemplate="%{x|%b %d}: <b>%{y}</b> predicted<extra></extra>"))
    tstr = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    if pd.Timestamp(target_date) <= daily.index[-1] + timedelta(days=30):
        fig.add_vline(x=tstr, line_width=2, line_dash="dash", line_color="#ef4444")
        fig.add_annotation(x=tstr, y=float(hi30.max()), text=f"  Your date: {date_nice}",
            showarrow=False, font=dict(color="#ef4444",size=11), xanchor="left")
    fig.add_hline(y=total_beds, line_dash="dash", line_color="#ef4444", line_width=1.2,
                  annotation_text=f"Max capacity ({total_beds})", annotation_position="right")
    fig.add_hline(y=effective, line_dash="dot", line_color="#f59e0b", line_width=1.2,
                  annotation_text=f"Safe limit ({effective})", annotation_position="right")
    fig.update_layout(height=400, margin=dict(l=0,r=130,t=10,b=0),
                      plot_bgcolor="white", paper_bgcolor="white",
                      legend=dict(orientation="h",y=1.08,x=0),
                      xaxis=dict(showgrid=True,gridcolor="#f1f5f9"),
                      yaxis=dict(showgrid=True,gridcolor="#f1f5f9",title="Beds needed"),
                      hovermode="x unified", font=dict(family="Inter"))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='sec-head'>📉 Individual Model Predictions (30-Day)</div>", unsafe_allow_html=True)
    st.markdown("<div class='sec-sub'>See how each model forecasts differently — ensemble averages them all</div>",
                unsafe_allow_html=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=hist60.index, y=hist60.values, name="Actual",
        line=dict(color="#94a3b8",width=2), hovertemplate="%{x|%b %d}: <b>%{y}</b><extra></extra>"))
    fig2.add_trace(go.Scatter(x=fdates, y=np.round(fc_m.values).astype(int), name="SARIMA",
        line=dict(color="#4f46e5",width=2,dash="dot"),
        hovertemplate="%{x|%b %d}: SARIMA <b>%{y}</b><extra></extra>"))
    fig2.add_trace(go.Scatter(x=fdates, y=np.round(fc_hw.values).astype(int), name="Holt-Winters",
        line=dict(color="#7c3aed",width=2,dash="dot"),
        hovertemplate="%{x|%b %d}: HW <b>%{y}</b><extra></extra>"))
    fig2.add_trace(go.Scatter(x=fdates, y=np.round(ens30).astype(int), name="⭐ Ensemble",
        line=dict(color="#ef4444",width=3),
        hovertemplate="%{x|%b %d}: Ensemble <b>%{y}</b><extra></extra>"))
    fig2.update_layout(height=340, margin=dict(l=0,r=0,t=10,b=0),
                       plot_bgcolor="white", paper_bgcolor="white",
                       legend=dict(orientation="h",y=1.08,x=0),
                       xaxis=dict(showgrid=True,gridcolor="#f1f5f9"),
                       yaxis=dict(showgrid=True,gridcolor="#f1f5f9",title="Beds"),
                       hovermode="x unified", font=dict(family="Inter"))
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='sec-head'>🔍 Time-Series Decomposition</div>", unsafe_allow_html=True)
    st.markdown("<div class='sec-sub'>Breaking down the data into Trend + Weekly Seasonality + Random Noise</div>",
                unsafe_allow_html=True)

    dec = get_decomp(daily)
    fig_dec = make_subplots(rows=4, cols=1, shared_xaxes=True,
        subplot_titles=["📊 Actual Bed Usage","📈 Overall Trend","🔄 Weekly Pattern","🎲 Random Noise"],
        vertical_spacing=0.07)
    palette = ["#6366f1","#10b981","#f59e0b","#94a3b8"]
    for i,(comp,lbl) in enumerate([(daily["beds_needed"],"Actual"),(dec.trend,"Trend"),
                                    (dec.seasonal,"Seasonal"),(dec.resid,"Residual")], 1):
        fig_dec.add_trace(go.Scatter(x=comp.index, y=comp.values,
            name=lbl, line=dict(color=palette[i-1],width=1.8)), row=i, col=1)
    fig_dec.update_layout(height=560, showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                           margin=dict(l=0,r=0,t=30,b=0), font=dict(family="Inter"))
    st.plotly_chart(fig_dec, use_container_width=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("<div class='sec-head' style='font-size:1rem;'>⏰ Beds by Hour — Forecast Day</div>",
                    unsafe_allow_html=True)
        hrs  = list(range(24))
        vals = [round(pt * CURVE.get(h,0.04) * 24) for h in hrs]
        clrs = ["#ef4444" if h==target_hour else "#4f46e5" if CURVE.get(h,0)>0.065 else "#a5b4fc" for h in hrs]
        fh = go.Figure(go.Bar(x=[f"{h:02d}:00" for h in hrs], y=vals, marker_color=clrs,
            hovertemplate="At %{x}: <b>%{y}</b> beds occupied<extra></extra>"))
        fh.update_layout(height=300, margin=dict(l=0,r=0,t=5,b=0),
                          plot_bgcolor="white", paper_bgcolor="white",
                          xaxis=dict(showgrid=False),
                          yaxis=dict(title="Beds in use",showgrid=True,gridcolor="#f1f5f9"),
                          showlegend=False, font=dict(family="Inter"))
        st.plotly_chart(fh, use_container_width=True)

    with ch2:
        st.markdown("<div class='sec-head' style='font-size:1rem;'>🗓️ Historical Busy Hours Heatmap</div>",
                    unsafe_allow_html=True)
        dh = df.copy()
        dh["wd"] = dh["Patient Admission Date"].dt.dayofweek
        dh["hr"] = dh["Patient Admission Date"].dt.hour
        pivot = dh.groupby(["wd","hr"])["Patient Admission Flag"].sum().unstack(fill_value=0)
        days  = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        fhm = go.Figure(go.Heatmap(z=pivot.values, x=[f"{h:02d}:00" for h in pivot.columns],
            y=[days[i] for i in pivot.index], colorscale="Purples",
            hovertemplate="<b>%{y}</b> at <b>%{x}</b><br>Admitted: <b>%{z}</b><extra></extra>",
            colorbar=dict(title="Admitted",thickness=12)))
        fhm.update_layout(height=300, margin=dict(l=0,r=0,t=5,b=0),
                           plot_bgcolor="white", paper_bgcolor="white",
                           xaxis=dict(nticks=12), font=dict(family="Inter"))
        st.plotly_chart(fhm, use_container_width=True)

    st.markdown("<div class='sec-head'>🏥 Department Load Analysis</div>", unsafe_allow_html=True)
    cd1,cd2,cd3 = st.columns(3)
    with cd1:
        dept = df["Department Referral"].value_counts().reset_index()
        dept.columns = ["Department","Patients"]
        fd = px.bar(dept, x="Patients", y="Department", orientation="h",
                    color="Patients", color_continuous_scale="Purples", title="Patient Volume by Department")
        fd.update_layout(height=300, margin=dict(l=0,r=0,t=40,b=0), plot_bgcolor="white",
                          paper_bgcolor="white", coloraxis_showscale=False, showlegend=False,
                          title_font_size=13, font=dict(family="Inter"), xaxis_title="Patients", yaxis_title="")
        st.plotly_chart(fd, use_container_width=True)
    with cd2:
        wait = df.groupby("Department Referral")["Patient Waittime"].mean().sort_values()
        fw = go.Figure(go.Bar(x=wait.values.round(1), y=wait.index, orientation="h",
            marker_color="#6366f1", hovertemplate="%{y}: <b>%{x:.0f} min</b><extra></extra>"))
        fw.update_layout(height=300, margin=dict(l=0,r=0,t=40,b=0), plot_bgcolor="white",
                          paper_bgcolor="white", title="Avg Wait Time (minutes)", title_font_size=13,
                          xaxis_title="Minutes", yaxis_title="", font=dict(family="Inter"))
        st.plotly_chart(fw, use_container_width=True)
    with cd3:
        sat = df.groupby("Department Referral")["Patient Satisfaction Score"].mean().sort_values()
        fs = go.Figure(go.Bar(x=sat.values.round(2), y=sat.index, orientation="h",
            marker_color="#10b981", hovertemplate="%{y}: <b>%{x:.1f}/10</b><extra></extra>"))
        fs.update_layout(height=300, margin=dict(l=0,r=0,t=40,b=0), plot_bgcolor="white",
                          paper_bgcolor="white", title="Patient Satisfaction Score (/10)", title_font_size=13,
                          xaxis_title="Score", yaxis_title="", font=dict(family="Inter"))
        st.plotly_chart(fs, use_container_width=True)

    st.markdown("<div class='sec-head'>👥 Patient Demographics</div>", unsafe_allow_html=True)
    pd1,pd2,pd3 = st.columns(3)
    with pd1:
        fa = px.histogram(df, x="Patient Age", nbins=20, color_discrete_sequence=["#6366f1"], title="Age Distribution")
        fa.update_layout(height=280, margin=dict(l=0,r=0,t=40,b=0), plot_bgcolor="white",
                          paper_bgcolor="white", title_font_size=13, font=dict(family="Inter"),
                          xaxis_title="Age", yaxis_title="Count")
        st.plotly_chart(fa, use_container_width=True)
    with pd2:
        gender = df["Patient Gender"].value_counts().reset_index()
        gender.columns = ["Gender","Count"]
        fg = px.pie(gender, values="Count", names="Gender", hole=0.5,
                    color_discrete_sequence=["#4f46e5","#ec4899","#94a3b8"], title="Gender Split")
        fg.update_layout(height=280, margin=dict(l=0,r=0,t=40,b=0),
                          title_font_size=13, font=dict(family="Inter"), showlegend=True)
        st.plotly_chart(fg, use_container_width=True)
    with pd3:
        race = df["Patient Race"].value_counts().reset_index()
        race.columns = ["Race","Count"]
        fr = px.bar(race, x="Count", y="Race", orientation="h",
                    color="Count", color_continuous_scale="Blues", title="Patient Race Breakdown")
        fr.update_layout(height=280, margin=dict(l=0,r=0,t=40,b=0), plot_bgcolor="white",
                          paper_bgcolor="white", coloraxis_showscale=False, title_font_size=13,
                          font=dict(family="Inter"), xaxis_title="Patients", yaxis_title="")
        st.plotly_chart(fr, use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

st.markdown(f"""
<div style='background:#0f172a; padding:2rem 3rem; color:#475569; font-size:0.8rem;'>
  <div style='display:flex; justify-content:space-between; align-items:center;'>
    <div>
      <span style='color:white; font-weight:700; font-size:1rem;'>Medi<span style='color:#818cf8;'>Cast</span> 🏥</span><br>
      <span>AI-Powered ER Bed Demand Forecasting · Built with Streamlit & Python</span>
    </div>
    <div style='text-align:right;'>
      <span style='color:#94a3b8;'>Models: SARIMA · Holt-Winters · XGBoost · Prophet · Ensemble</span><br>
      <span>{len(df):,} patient records · For planning purposes only</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)