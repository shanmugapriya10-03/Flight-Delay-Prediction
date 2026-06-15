import streamlit as st
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt
import requests
from datetime import datetime

# ─── API KEYS ──────────────────────────────────────────────────────────────────
AVIATION_API_KEY = "c53718426ee2a844d151bac949b4d9af"
WEATHER_API_KEY  = "7150520ea813b11aa83d02b2901b03c7"

# ─── AIRPORT DATA ──────────────────────────────────────────────────────────────
AIRPORTS = {
    'JFK': {'city': 'New York (JFK)',       'lat': 40.6413,  'lon': -73.7781},
    'LGA': {'city': 'New York (LGA)',       'lat': 40.7769,  'lon': -73.8740},
    'ORD': {'city': 'Chicago (ORD)',        'lat': 41.9742,  'lon': -87.9073},
    'ATL': {'city': 'Atlanta (ATL)',        'lat': 33.6407,  'lon': -84.4277},
    'DFW': {'city': 'Dallas (DFW)',         'lat': 32.8998,  'lon': -97.0403},
    'LAX': {'city': 'Los Angeles (LAX)',    'lat': 33.9425,  'lon': -118.4081},
    'MIA': {'city': 'Miami (MIA)',          'lat': 25.7959,  'lon': -80.2870},
    'SFO': {'city': 'San Francisco (SFO)', 'lat': 37.6213,  'lon': -122.3790},
    'SEA': {'city': 'Seattle (SEA)',        'lat': 47.4502,  'lon': -122.3088},
    'BOS': {'city': 'Boston (BOS)',         'lat': 42.3656,  'lon': -71.0096},
    'DEN': {'city': 'Denver (DEN)',         'lat': 39.8561,  'lon': -104.6737},
    'LAS': {'city': 'Las Vegas (LAS)',      'lat': 36.0840,  'lon': -115.1537},
}

ORIGIN_CODES = ['JFK', 'ORD', 'ATL', 'DFW', 'LGA']
DEST_CODES   = ['LAX', 'MIA', 'SFO', 'SEA', 'BOS']

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FlightIQ — Delay Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── THEME STATE ───────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "history" not in st.session_state:
    st.session_state.history = []
if "bookmarks" not in st.session_state:
    st.session_state.bookmarks = []

dark = st.session_state.dark_mode

# ─── THEME VARIABLES ───────────────────────────────────────────────────────────
if dark:
    BG        = "#07090f"
    SURFACE   = "#0d1117"
    CARD      = "#111827"
    BORDER    = "#1c2a3a"
    TEXT      = "#f1f5f9"
    MUTED     = "#475569"
    SUBMUTED  = "#64748b"
    ACCENT    = "#2563eb"
    ACCENT2   = "#0ea5e9"
    GREEN     = "#10b981"
    YELLOW    = "#f59e0b"
    RED       = "#ef4444"
    PLOT_BG   = "#111827"
    TOGGLE_BG = "#1c2a3a"
    TOGGLE_IC = "☀️"
    TOGGLE_LB = "Light Mode"
else:
    BG        = "#f8fafc"
    SURFACE   = "#ffffff"
    CARD      = "#f1f5f9"
    BORDER    = "#e2e8f0"
    TEXT      = "#0f172a"
    MUTED     = "#94a3b8"
    SUBMUTED  = "#64748b"
    ACCENT    = "#2563eb"
    ACCENT2   = "#0284c7"
    GREEN     = "#059669"
    YELLOW    = "#d97706"
    RED       = "#dc2626"
    PLOT_BG   = "#ffffff"
    TOGGLE_BG = "#e2e8f0"
    TOGGLE_IC = "🌙"
    TOGGLE_LB = "Dark Mode"

# ─── DYNAMIC CSS ───────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500;700&display=swap');

:root {{
    --bg:      {BG};
    --surface: {SURFACE};
    --card:    {CARD};
    --border:  {BORDER};
    --accent:  {ACCENT};
    --accent2: {ACCENT2};
    --green:   {GREEN};
    --yellow:  {YELLOW};
    --red:     {RED};
    --text:    {TEXT};
    --muted:   {MUTED};
    --sub:     {SUBMUTED};
    --font:    'Syne', sans-serif;
    --mono:    'JetBrains Mono', monospace;
}}

html, body, [class*="css"] {{
    font-family: var(--font) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}}
.stApp {{ background: var(--bg) !important; }}
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding: 1.2rem 2rem 3rem !important; max-width: 1400px !important; }}

/* ── TOPBAR ── */
.topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.9rem 1.4rem;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 16px;
    margin-bottom: 1.2rem;
}}
.topbar-logo {{
    font-family: var(--mono);
    font-size: 1.25rem;
    font-weight: 700;
    color: {ACCENT2};
    letter-spacing: -1px;
}}
.topbar-logo span {{ color: {MUTED}; font-weight: 300; }}
.topbar-right {{ display: flex; align-items: center; gap: 14px; }}
.live-badge {{
    display: inline-flex; align-items: center; gap: 7px;
    background: {'rgba(16,185,129,0.1)' if dark else 'rgba(5,150,105,0.08)'};
    border: 1px solid {'rgba(16,185,129,0.25)' if dark else 'rgba(5,150,105,0.2)'};
    color: {GREEN};
    padding: 5px 13px; border-radius: 30px;
    font-family: var(--mono); font-size: 0.7rem; font-weight: 600;
    letter-spacing: 1.5px; text-transform: uppercase;
}}
.live-dot {{
    width: 6px; height: 6px;
    background: {GREEN}; border-radius: 50%;
    animation: blink 1.4s ease-in-out infinite;
}}
@keyframes blink {{
    0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.25; }}
}}
.topbar-time {{
    font-family: var(--mono); font-size: 0.75rem;
    color: {MUTED}; letter-spacing: 0.5px;
}}

/* ── TOGGLE BUTTON ── */
.toggle-btn {{
    display: inline-flex; align-items: center; gap: 8px;
    background: {TOGGLE_BG};
    border: 1px solid {BORDER};
    border-radius: 30px;
    padding: 5px 14px;
    font-size: 0.78rem; font-family: var(--mono);
    color: {TEXT}; cursor: pointer; font-weight: 500;
    transition: all 0.2s;
}}

/* ── STAT CARDS ── */
.stat-row {{
    display: grid; grid-template-columns: repeat(4, 1fr);
    gap: 1rem; margin-bottom: 1.3rem;
}}
.stat-card {{
    background: {CARD}; border: 1px solid {BORDER};
    border-radius: 14px; padding: 1.1rem 1.3rem;
    position: relative; overflow: hidden;
    transition: border-color 0.2s, transform 0.2s;
}}
.stat-card:hover {{ border-color: {ACCENT}44; transform: translateY(-2px); }}
.stat-card::after {{
    content: ''; position: absolute;
    bottom: 0; left: 0; right: 0; height: 2px; border-radius: 0 0 14px 14px;
}}
.stat-card.blue::after  {{ background: linear-gradient(90deg, {ACCENT}, transparent); }}
.stat-card.cyan::after  {{ background: linear-gradient(90deg, {ACCENT2}, transparent); }}
.stat-card.green::after {{ background: linear-gradient(90deg, {GREEN}, transparent); }}
.stat-card.red::after   {{ background: linear-gradient(90deg, {RED}, transparent); }}
.stat-icon {{ font-size: 1.4rem; margin-bottom: 5px; }}
.stat-label {{ font-size: 0.66rem; text-transform: uppercase; letter-spacing: 1.5px; color: {MUTED}; margin-bottom: 3px; font-family: var(--mono); }}
.stat-value {{ font-size: 1.6rem; font-weight: 800; line-height: 1; font-family: var(--mono); }}
.stat-value.blue  {{ color: {ACCENT}; }}
.stat-value.cyan  {{ color: {ACCENT2}; }}
.stat-value.green {{ color: {GREEN}; }}
.stat-value.red   {{ color: {RED}; }}
.stat-sub {{ font-size: 0.68rem; color: {MUTED}; margin-top: 4px; }}

/* ── SECTION TITLE ── */
.section-title {{
    font-family: var(--mono); font-size: 0.7rem;
    text-transform: uppercase; letter-spacing: 2px; color: {MUTED};
    margin-bottom: 0.9rem; display: flex; align-items: center; gap: 10px;
}}
.section-title::after {{
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(90deg, {BORDER}, transparent);
}}

/* ── INPUTS ── */
.stSelectbox > div > div,
.stTextInput > div > div > input {{
    background: {SURFACE} !important; border: 1px solid {BORDER} !important;
    border-radius: 10px !important; color: {TEXT} !important;
    font-family: var(--font) !important; font-size: 0.9rem !important;
}}
.stSelectbox > div > div:focus-within,
.stTextInput > div > div > input:focus {{
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 3px {ACCENT}18 !important;
}}
label {{ color: {SUBMUTED} !important; font-size: 0.7rem !important; text-transform: uppercase !important; letter-spacing: 1px !important; font-family: var(--mono) !important; }}
.stSlider > div > div > div > div {{ background: {ACCENT} !important; }}

/* ── BUTTONS ── */
.stButton > button {{
    background: linear-gradient(135deg, {ACCENT} 0%, #1d4ed8 100%) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    font-family: var(--font) !important; font-weight: 700 !important;
    font-size: 0.9rem !important; padding: 0.6rem 1.4rem !important;
    transition: all 0.2s !important;
}}
.stButton > button:hover {{
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px {ACCENT}44 !important;
}}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {{
    background: {SURFACE} !important; border-radius: 12px !important;
    padding: 5px !important; gap: 3px !important; border: 1px solid {BORDER} !important;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent !important; color: {MUTED} !important;
    border-radius: 8px !important; padding: 0.45rem 1.2rem !important;
    font-size: 0.85rem !important; font-weight: 600 !important;
    border: none !important; font-family: var(--font) !important;
}}
.stTabs [aria-selected="true"] {{
    background: {ACCENT} !important; color: white !important;
    box-shadow: 0 2px 10px {ACCENT}44 !important;
}}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 1rem !important; }}

/* ── METRICS ── */
[data-testid="metric-container"] {{
    background: {SURFACE} !important; border: 1px solid {BORDER} !important;
    border-radius: 12px !important; padding: 0.85rem 1rem !important;
}}
[data-testid="metric-container"] label {{ color: {MUTED} !important; }}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: {TEXT} !important; font-family: var(--mono) !important; font-size: 1.35rem !important;
}}

/* ── CARDS ── */
.airport-card {{
    background: {SURFACE}; border: 1px solid {BORDER};
    border-radius: 12px; padding: 0.95rem 1.1rem; margin-bottom: 0.7rem;
    transition: border-color 0.2s, transform 0.2s;
}}
.airport-card:hover {{ border-color: {ACCENT}44; transform: translateY(-1px); }}
.airport-code {{ font-family: var(--mono); font-size: 1.1rem; font-weight: 700; color: {ACCENT2}; letter-spacing: 1px; }}
.airport-city {{ font-size: 0.73rem; color: {MUTED}; margin-bottom: 5px; font-family: var(--mono); }}
.weather-row {{ display: flex; gap: 7px; flex-wrap: wrap; margin-top: 5px; }}
.weather-pill {{
    background: {'rgba(28,42,58,0.8)' if dark else CARD};
    border: 1px solid {BORDER}; border-radius: 20px;
    padding: 2px 9px; color: {SUBMUTED};
    font-size: 0.76rem; font-family: var(--mono);
}}
.risk-badge {{ display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 0.7rem; font-weight: 700; font-family: var(--mono); letter-spacing: 0.5px; }}
.risk-low    {{ background: {GREEN}18; color: {GREEN}; border: 1px solid {GREEN}33; }}
.risk-medium {{ background: {YELLOW}18; color: {YELLOW}; border: 1px solid {YELLOW}33; }}
.risk-high   {{ background: {RED}18; color: {RED}; border: 1px solid {RED}33; }}

/* ── RECOMMENDATION BOX ── */
.rec-box {{
    background: {SURFACE}; border-left: 3px solid {ACCENT};
    border-radius: 0 12px 12px 0; padding: 0.95rem 1.2rem;
    margin: 0.4rem 0; font-size: 0.86rem; line-height: 1.9; color: {SUBMUTED};
}}
.notfound-box {{
    background: {SURFACE}; border: 1px solid {YELLOW}33;
    border-left: 3px solid {YELLOW}; border-radius: 0 12px 12px 0;
    padding: 1.1rem 1.3rem; font-size: 0.84rem; line-height: 1.9; color: {SUBMUTED};
}}

/* ── HISTORY CARD ── */
.hist-card {{
    background: {SURFACE}; border: 1px solid {BORDER};
    border-radius: 10px; padding: 0.8rem 1rem; margin-bottom: 8px;
    font-family: var(--mono); font-size: 0.78rem;
}}
.hist-route {{ color: {ACCENT2}; font-weight: 700; font-size: 0.9rem; }}
.hist-meta {{ color: {MUTED}; margin-top: 3px; }}

/* ── PROGRESS BAR ── */
.prog-wrap {{ background: {CARD}; border-radius: 8px; height: 10px; overflow: hidden; margin: 6px 0 12px; }}
.prog-fill {{ height: 100%; border-radius: 8px; transition: width 0.6s ease; }}

/* ── BOOKMARK PILL ── */
.bm-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    background: {ACCENT}18; border: 1px solid {ACCENT}33;
    border-radius: 20px; padding: 4px 12px;
    font-family: var(--mono); font-size: 0.72rem; color: {ACCENT2};
    margin: 3px;
}}

hr {{ border-color: {BORDER} !important; }}
.stAlert {{ border-radius: 10px !important; }}
</style>
""", unsafe_allow_html=True)

# ─── MATPLOTLIB THEME ──────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': PLOT_BG, 'axes.facecolor':  PLOT_BG,
    'axes.edgecolor':   BORDER,  'axes.labelcolor':  SUBMUTED,
    'xtick.color':      SUBMUTED,'ytick.color':      SUBMUTED,
    'text.color':       TEXT,    'grid.color':       BORDER,
    'grid.linestyle':   '--',    'grid.alpha':       0.5,
})

# ─── LOAD MODELS ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    reg_model = joblib.load("models/reg_model.pkl")
    clf_model = joblib.load("models/clf_model.pkl")
    scaler    = joblib.load("models/scaler.pkl")
    features  = joblib.load("models/features.pkl")
    return reg_model, clf_model, scaler, features

reg_model, clf_model, scaler, features = load_models()

# ─── API HELPERS ───────────────────────────────────────────────────────────────
def get_weather_by_coords(lat, lon):
    try:
        url = (f"http://api.openweathermap.org/data/2.5/weather"
               f"?lat={lat}&lon={lon}&appid={WEATHER_API_KEY}&units=metric")
        r = requests.get(url, timeout=6).json()
        if r.get("cod") == 200:
            return {
                "temp":        round(r["main"]["temp"], 1),
                "humidity":    r["main"]["humidity"],
                "wind_mph":    round(r["wind"]["speed"] * 2.237, 1),
                "description": r["weather"][0]["description"].title(),
                "visibility":  r.get("visibility", 10000) // 1000,
            }
    except:
        pass
    return None

def get_flight(flight_no):
    try:
        url = (f"http://api.aviationstack.com/v1/flights"
               f"?access_key={AVIATION_API_KEY}&flight_iata={flight_no}&limit=5")
        r = requests.get(url, timeout=10).json()
        flights = r.get("data", [])
        if flights:
            active = [f for f in flights if f.get("flight_status") in ("active","scheduled")]
            f = active[0] if active else flights[0]
            return {
                "airline":       f.get("airline", {}).get("name", "Unknown"),
                "status":        f.get("flight_status", "unknown").upper(),
                "dep_airport":   f.get("departure", {}).get("airport", "N/A"),
                "dep_iata":      f.get("departure", {}).get("iata", ""),
                "dep_scheduled": (f.get("departure", {}).get("scheduled") or "")[:16],
                "dep_actual":    ((f.get("departure", {}).get("actual") or f.get("departure", {}).get("estimated")) or "")[:16],
                "dep_delay":     f.get("departure", {}).get("delay") or 0,
                "arr_airport":   f.get("arrival", {}).get("airport", "N/A"),
                "arr_iata":      f.get("arrival", {}).get("iata", ""),
                "arr_scheduled": (f.get("arrival", {}).get("scheduled") or "")[:16],
                "arr_actual":    ((f.get("arrival", {}).get("actual") or f.get("arrival", {}).get("estimated")) or "")[:16],
                "arr_delay":     f.get("arrival", {}).get("delay") or 0,
            }
    except:
        pass
    return None

# ══════════════════════════════════════════════════════════════════════
# TOPBAR
# ══════════════════════════════════════════════════════════════════════
now = datetime.now()
col_logo, col_right = st.columns([3, 1])
with col_logo:
    st.markdown(f"""
<div class="topbar">
    <div class="topbar-logo">✈ Flight<span>IQ</span></div>
    <div class="topbar-right">
        <div class="live-badge"><div class="live-dot"></div> Live System</div>
        <div class="topbar-time">{now.strftime("%a %d %b %Y · %H:%M")}</div>
    </div>
</div>
""", unsafe_allow_html=True)

with col_right:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button(f"{TOGGLE_IC}  {TOGGLE_LB}", use_container_width=True):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

# ══════════════════════════════════════════════════════════════════════
# STAT CARDS
# ══════════════════════════════════════════════════════════════════════
total_preds = len(st.session_state.history)
avg_delay   = round(sum(h["delay"] for h in st.session_state.history) / total_preds, 1) if total_preds else 0
high_risk   = sum(1 for h in st.session_state.history if h["prob"] > 0.7)

st.markdown(f"""
<div class="stat-row">
    <div class="stat-card blue">
        <div class="stat-icon">🧠</div>
        <div class="stat-label">ML Engine</div>
        <div class="stat-value blue">XGBoost</div>
        <div class="stat-sub">Regression + Classification</div>
    </div>
    <div class="stat-card cyan">
        <div class="stat-icon">🔍</div>
        <div class="stat-label">Explainability</div>
        <div class="stat-value cyan">SHAP</div>
        <div class="stat-sub">Per-prediction insights</div>
    </div>
    <div class="stat-card green">
        <div class="stat-icon">📊</div>
        <div class="stat-label">Predictions Made</div>
        <div class="stat-value green">{total_preds}</div>
        <div class="stat-sub">Avg delay: {avg_delay} min</div>
    </div>
    <div class="stat-card red">
        <div class="stat-icon">⚠️</div>
        <div class="stat-label">High Risk Flagged</div>
        <div class="stat-value red">{high_risk}</div>
        <div class="stat-sub">This session</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🤖  AI Prediction",
    "🛫  Flight Lookup",
    "🌦  Airport Weather",
    "📋  Prediction History",
    "🔖  Bookmarks"
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — AI PREDICTION
# ════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-title">✈ Flight Parameters</div>', unsafe_allow_html=True)
        airline = st.selectbox("Airline", [0,1,2,3,4],
            format_func=lambda x: ['AA – American Airlines','UA – United Airlines',
                                    'DL – Delta Air Lines','SW – Southwest Airlines',
                                    'NK – Spirit Airlines'][x])
        origin = st.selectbox("Origin Airport", [0,1,2,3,4],
            format_func=lambda x: ['JFK – Kennedy, New York','ORD – O\'Hare, Chicago',
                                    'ATL – Hartsfield-Jackson, Atlanta','DFW – Dallas/Fort Worth',
                                    'LGA – LaGuardia, New York'][x])
        destination = st.selectbox("Destination Airport", [0,1,2,3,4],
            format_func=lambda x: ['LAX – Los Angeles','MIA – Miami',
                                    'SFO – San Francisco','SEA – Seattle-Tacoma',
                                    'BOS – Boston Logan'][x])
        distance = st.slider("Distance (miles)", 200, 3000, 1190, step=10)

    with col_right:
        st.markdown('<div class="section-title">🌦 Conditions & Timing</div>', unsafe_allow_html=True)
        dep_hour = st.slider("Departure Hour (24h)", 0, 23, 14)
        month    = st.slider("Month", 1, 12, now.month)

        origin_key   = ORIGIN_CODES[origin]
        airport_info = AIRPORTS.get(origin_key, {'lat': 40.64, 'lon': -73.77, 'city': origin_key})
        weather      = get_weather_by_coords(airport_info['lat'], airport_info['lon'])

        if weather:
            st.markdown(f"""
<div class="airport-card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
        <div class="airport-code">{origin_key}</div>
        <span style="font-size:0.68rem;color:{MUTED};font-family:var(--mono)">LIVE WEATHER</span>
    </div>
    <div class="airport-city">{airport_info['city']}</div>
    <div class="weather-row">
        <span class="weather-pill">🌡️ {weather['temp']}°C</span>
        <span class="weather-pill">💧 {weather['humidity']}%</span>
        <span class="weather-pill">💨 {weather['wind_mph']} mph</span>
        <span class="weather-pill">👁 {weather.get('visibility','N/A')} km</span>
    </div>
    <div style="margin-top:5px;font-size:0.76rem;color:{SUBMUTED}">{weather['description']}</div>
</div>
""", unsafe_allow_html=True)
            wind_speed = st.slider("Wind Speed (mph) — auto-filled from live data", 0, 100, int(weather['wind_mph']))
        else:
            wind_speed = st.slider("Wind Speed (mph)", 0, 100, 20)

    st.markdown("---")

    btn_col, bm_col = st.columns([4, 1])
    with btn_col:
        predict_clicked = st.button("⚡  Run AI Prediction", type="primary", use_container_width=True)
    with bm_col:
        bm_clicked = st.button("🔖 Bookmark Route", use_container_width=True)

    if bm_clicked:
        route_str = f"{ORIGIN_CODES[origin]} → {DEST_CODES[destination]}"
        if route_str not in st.session_state.bookmarks:
            st.session_state.bookmarks.append(route_str)
            st.success(f"Bookmarked: {route_str}")
        else:
            st.info("Already bookmarked!")

    if predict_clicked:
        input_arr    = np.array([[airline, origin, destination, distance, dep_hour, month, wind_speed]])
        input_scaled = scaler.transform(input_arr)

        delay_min  = max(0, float(reg_model.predict(input_scaled)[0]))
        delay_prob = float(clf_model.predict_proba(input_scaled)[0][1])
        smart_delay = delay_min + (wind_speed * 0.3)

        # Save to history
        st.session_state.history.append({
            "time":        now.strftime("%H:%M"),
            "route":       f"{ORIGIN_CODES[origin]} → {DEST_CODES[destination]}",
            "airline":     ['AA','UA','DL','SW','NK'][airline],
            "delay":       round(delay_min, 1),
            "prob":        round(delay_prob, 3),
            "wind":        wind_speed,
        })

        risk_label = "🔴 HIGH RISK" if delay_prob > 0.7 else "🟡 MODERATE" if delay_prob > 0.4 else "🟢 ON TIME"
        prob_color = RED if delay_prob > 0.7 else YELLOW if delay_prob > 0.4 else GREEN

        st.markdown('<div class="section-title">📊 Prediction Results</div>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        with m1: st.metric("⏱ Predicted Delay",  f"{delay_min:.0f} min")
        with m2: st.metric("🧠 Smart Score",       f"{smart_delay:.0f} min")
        with m3: st.metric("📈 Delay Probability", f"{delay_prob*100:.1f}%")
        with m4: st.metric("🚦 Risk Level",        risk_label)

        # Probability bar
        st.markdown(f"""
<div style="margin:8px 0 4px;font-size:0.72rem;font-family:var(--mono);color:{MUTED}">DELAY PROBABILITY</div>
<div class="prog-wrap">
    <div class="prog-fill" style="width:{delay_prob*100:.1f}%;background:{prob_color}"></div>
</div>
""", unsafe_allow_html=True)

        ch1, ch2 = st.columns(2, gap="large")

        with ch1:
            st.markdown('<div class="section-title">📊 Probability Breakdown</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5, 2.8))
            cats   = ['On Time', 'Delayed']
            vals   = [1 - delay_prob, delay_prob]
            colors = [GREEN, RED]
            bars   = ax.barh(cats, vals, color=colors, height=0.42, edgecolor='none')
            ax.set_xlim(0, 1.2)
            ax.set_xlabel("Probability", fontsize=9)
            ax.grid(axis='x', alpha=0.4)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                        f'{val*100:.1f}%', va='center', fontsize=10,
                        fontweight='bold', color=TEXT)
            ax.spines[['top','right','left']].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

        with ch2:
            st.markdown('<div class="section-title">⏱ Delay Distribution</div>', unsafe_allow_html=True)
            fig2, ax2 = plt.subplots(figsize=(5, 2.8))
            buckets = ['< 15 min', '15–30', '30–60', '> 60 min']
            base    = [max(0,0.5-delay_prob*0.4), max(0,0.25-delay_prob*0.1),
                       max(0,delay_prob*0.35),    max(0,delay_prob*0.3)]
            total   = sum(base) or 1
            base    = [b/total for b in base]
            bar_colors = [GREEN, ACCENT2, YELLOW, RED]
            b3 = ax2.bar(buckets, base, color=bar_colors, edgecolor='none', width=0.52)
            ax2.set_ylabel("Probability", fontsize=9)
            ax2.set_ylim(0, max(base)*1.4)
            ax2.grid(axis='y', alpha=0.4)
            for bar, val in zip(b3, base):
                ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                         f'{val*100:.0f}%', ha='center', fontsize=8, color=MUTED)
            ax2.spines[['top','right','left']].set_visible(False)
            for t in ax2.get_xticklabels(): t.set_fontsize(8)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close()

        # Recommendations
        st.markdown('<div class="section-title">💡 Smart Recommendations</div>', unsafe_allow_html=True)
        if delay_prob > 0.7:
            st.error("⚠️ HIGH DELAY RISK DETECTED")
            st.markdown(f"""<div class="rec-box">
🕐 Book an <strong style="color:{TEXT}">earlier flight</strong> — pre-noon departures have fewer delays<br>
🔄 Consider alternate airports near <strong style="color:{TEXT}">{ORIGIN_CODES[origin]}</strong><br>
🧳 Build a <strong style="color:{TEXT}">2+ hour buffer</strong> for connecting flights<br>
📱 Enable flight alerts on your airline app for live gate updates<br>
🌦 Wind: <strong style="color:{RED}">{wind_speed} mph</strong> — contributing to delay risk
</div>""", unsafe_allow_html=True)
        elif delay_prob > 0.4:
            st.warning("⚠️ MODERATE DELAY RISK")
            st.markdown(f"""<div class="rec-box">
⏰ Arrive <strong style="color:{TEXT}">30–45 min earlier</strong> than usual<br>
🔄 Check airline app for gate changes before heading to terminal<br>
☕ Minor delay of ~<strong style="color:{TEXT}">{delay_min:.0f} min</strong> expected — plan accordingly
</div>""", unsafe_allow_html=True)
        else:
            st.success("✅ LOW DELAY RISK — smooth flight expected!")
            st.markdown(f"""<div class="rec-box">
✈️ Your flight looks <strong style="color:{TEXT}">on time</strong> based on current conditions<br>
💨 Wind at {origin_key}: <strong style="color:{GREEN}">{wind_speed} mph</strong> — well within normal range<br>
🟢 Standard check-in time is sufficient — have a great flight!
</div>""", unsafe_allow_html=True)

        # SHAP
        st.markdown('<div class="section-title">🔍 SHAP Explainability — Why This Prediction?</div>', unsafe_allow_html=True)
        explainer   = shap.TreeExplainer(reg_model)
        shap_values = explainer(input_scaled)
        fig3, ax3   = plt.subplots(figsize=(9, 3.2))
        shap.plots.waterfall(shap_values[0], show=False)
        fig3.patch.set_facecolor(PLOT_BG)
        st.pyplot(fig3)
        plt.close()

# ════════════════════════════════════════════════════════════════════
# TAB 2 — LIVE FLIGHT LOOKUP
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">🛫 Real-Time Flight Status</div>', unsafe_allow_html=True)
    fl_col, btn_col2 = st.columns([3, 1])
    with fl_col:
        flight_no = st.text_input("Flight Number", placeholder="e.g. AA100, UA500, DL200",
                                  label_visibility="collapsed")
    with btn_col2:
        lookup_clicked = st.button("🔍  Fetch Status", use_container_width=True)

    if lookup_clicked and flight_no.strip():
        with st.spinner(f"Fetching live data for {flight_no.upper()}..."):
            result = get_flight(flight_no.strip().upper())

        if result:
            sc_map = {'ACTIVE':'#10b981','LANDED':'#3b82f6','SCHEDULED':'#0ea5e9',
                      'CANCELLED':'#ef4444','DIVERTED':'#f59e0b','UNKNOWN':'#475569'}
            sc = sc_map.get(result['status'], '#475569')

            st.markdown(f"""
<div class="airport-card" style="border-color:{sc}44;margin-bottom:1rem">
    <div style="display:flex;justify-content:space-between;align-items:center">
        <div>
            <span style="font-family:var(--mono);font-size:1.35rem;font-weight:700;color:{TEXT};letter-spacing:1px">
                {flight_no.upper()}
            </span>
            <span style="color:{MUTED};margin-left:12px;font-size:0.84rem">{result['airline']}</span>
        </div>
        <span style="background:{sc}18;border:1px solid {sc}44;color:{sc};
                     padding:4px 14px;border-radius:20px;font-family:var(--mono);
                     font-size:0.72rem;font-weight:700;letter-spacing:1px">
            {result['status']}
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown('<div class="section-title">🛫 Departure</div>', unsafe_allow_html=True)
                st.markdown(f"""
<div class="airport-card">
    <div class="airport-code">{result['dep_iata'] or '—'}</div>
    <div class="airport-city">{result['dep_airport']}</div>
    <div style="font-size:0.8rem;color:{SUBMUTED};margin-top:8px;line-height:2">
        Scheduled: <strong style="color:{TEXT}">{result['dep_scheduled'] or 'N/A'}</strong><br>
        Actual/Est: <strong style="color:{TEXT}">{result['dep_actual'] or 'N/A'}</strong>
    </div>
</div>""", unsafe_allow_html=True)
                d = result['dep_delay']
                if d > 30:   st.error(f"🔴 Delayed by **{d} minutes**")
                elif d > 0:  st.warning(f"🟡 Minor delay: {d} min")
                else:        st.success("🟢 Departed on time")

            with c2:
                st.markdown('<div class="section-title">🛬 Arrival</div>', unsafe_allow_html=True)
                st.markdown(f"""
<div class="airport-card">
    <div class="airport-code">{result['arr_iata'] or '—'}</div>
    <div class="airport-city">{result['arr_airport']}</div>
    <div style="font-size:0.8rem;color:{SUBMUTED};margin-top:8px;line-height:2">
        Scheduled: <strong style="color:{TEXT}">{result['arr_scheduled'] or 'N/A'}</strong><br>
        Actual/Est: <strong style="color:{TEXT}">{result['arr_actual'] or 'N/A'}</strong>
    </div>
</div>""", unsafe_allow_html=True)
                d2 = result['arr_delay']
                if d2 > 30:  st.error(f"🔴 Arrival delayed by **{d2} minutes**")
                elif d2 > 0: st.warning(f"🟡 Minor arrival delay: {d2} min")
                else:        st.success("🟢 On-time arrival expected")

            st.markdown("---")
            st.markdown('<div class="section-title">🤖 Combined AI + Real-Time Forecast</div>', unsafe_allow_html=True)
            inp   = np.array([[0, 0, 0, 1000, dep_hour if 'dep_hour' in dir() else 14, now.month, 20]])
            inp_s = scaler.transform(inp)
            ml_delay = max(0, float(reg_model.predict(inp_s)[0]))
            combined = (ml_delay * 0.4) + (result['dep_delay'] * 0.6)
            i1, i2, i3 = st.columns(3)
            with i1: st.metric("✈ Real Departure Delay", f"{result['dep_delay']} min")
            with i2: st.metric("🤖 ML Model Estimate",   f"{ml_delay:.0f} min")
            with i3: st.metric("🧠 Combined Forecast",   f"{combined:.0f} min")
        else:
            st.markdown(f"""
<div class="notfound-box">
    <div style="font-size:0.95rem;font-weight:700;color:{YELLOW};margin-bottom:10px">
        ✈ Flight <span style="font-family:var(--mono)">{flight_no.upper()}</span> — Not Found in Live Feed
    </div>
    <strong style="color:{TEXT}">Why this happens (it's normal):</strong><br>
    • AviationStack <strong style="color:{TEXT}">free plan</strong> only returns flights active/departed within ~24 hours<br>
    • Past/completed flights are not available on free tier<br>
    • Indian domestic flights have limited free-plan coverage<br><br>
    <strong style="color:{TEXT}">Try these active flights:</strong><br>
    <code style="color:{ACCENT2}">AA100</code> &nbsp;·&nbsp;
    <code style="color:{ACCENT2}">DL400</code> &nbsp;·&nbsp;
    <code style="color:{ACCENT2}">UA900</code> &nbsp;·&nbsp;
    <code style="color:{ACCENT2}">BA178</code><br><br>
    <strong style="color:{TEXT}">For historical data:</strong><br>
    🌐 <a href="https://www.flightradar24.com" target="_blank" style="color:{ACCENT2}">FlightRadar24.com</a>
    &nbsp;·&nbsp;
    🌐 <a href="https://www.flightaware.com" target="_blank" style="color:{ACCENT2}">FlightAware.com</a>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════
# TAB 3 — AIRPORT WEATHER
# ════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">🌦 Live Weather — All 12 Major US Airports</div>', unsafe_allow_html=True)
    if st.button("🔄  Load All Airport Weather", use_container_width=False):
        col_a, col_b, col_c = st.columns(3, gap="medium")
        cols_cycle = [col_a, col_b, col_c]
        for i, (code, info) in enumerate(AIRPORTS.items()):
            w = get_weather_by_coords(info['lat'], info['lon'])
            with cols_cycle[i % 3]:
                if w:
                    if w['wind_mph'] > 40:
                        rc, rt = "risk-high",   "🔴 High Risk"
                    elif w['wind_mph'] > 20:
                        rc, rt = "risk-medium", "🟡 Moderate"
                    else:
                        rc, rt = "risk-low",    "🟢 Low Risk"
                    st.markdown(f"""
<div class="airport-card">
    <div style="display:flex;justify-content:space-between;align-items:flex-start">
        <div><div class="airport-code">{code}</div><div class="airport-city">{info['city']}</div></div>
        <span class="risk-badge {rc}">{rt}</span>
    </div>
    <div class="weather-row">
        <span class="weather-pill">🌡️ {w['temp']}°C</span>
        <span class="weather-pill">💧 {w['humidity']}%</span>
        <span class="weather-pill">💨 {w['wind_mph']} mph</span>
        <span class="weather-pill">👁 {w['visibility']} km</span>
    </div>
    <div style="margin-top:5px;font-size:0.74rem;color:{SUBMUTED}">{w['description']}</div>
</div>
""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
<div class="airport-card" style="border-color:{RED}33">
    <div class="airport-code">{code}</div>
    <div class="airport-city">{info['city']}</div>
    <div style="font-size:0.76rem;color:{RED};margin-top:6px">⚠️ Check API key</div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
<div class="airport-card" style="text-align:center;padding:2.5rem">
    <div style="font-size:2.5rem;margin-bottom:10px">🌍</div>
    <div style="color:{SUBMUTED};font-size:0.86rem;line-height:1.9">
        Click <strong style="color:{ACCENT}">Load All Airport Weather</strong> to fetch live conditions<br>
        for all 12 major US airports using GPS coordinates
    </div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════
# TAB 4 — PREDICTION HISTORY  ← NEW FEATURE
# ════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">📋 Prediction History — This Session</div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.markdown(f"""
<div class="airport-card" style="text-align:center;padding:2rem">
    <div style="font-size:2rem;margin-bottom:8px">📭</div>
    <div style="color:{SUBMUTED};font-size:0.86rem">No predictions yet. Run a prediction in the AI tab.</div>
</div>
""", unsafe_allow_html=True)
    else:
        # Summary chart
        if len(st.session_state.history) >= 2:
            fig_h, ax_h = plt.subplots(figsize=(9, 2.8))
            routes  = [h["route"] for h in st.session_state.history]
            delays  = [h["delay"] for h in st.session_state.history]
            probs   = [h["prob"]*100 for h in st.session_state.history]
            x       = range(len(routes))
            bar_c   = [RED if p > 70 else YELLOW if p > 40 else GREEN for p in probs]
            ax_h.bar(x, delays, color=bar_c, edgecolor='none', width=0.55)
            ax_h.set_xticks(list(x))
            ax_h.set_xticklabels(routes, fontsize=8, rotation=15)
            ax_h.set_ylabel("Predicted Delay (min)", fontsize=9)
            ax_h.grid(axis='y', alpha=0.4)
            ax_h.spines[['top','right','left']].set_visible(False)
            fig_h.tight_layout()
            st.pyplot(fig_h)
            plt.close()

        st.markdown("---")
        for h in reversed(st.session_state.history):
            prob_c = RED if h["prob"] > 0.7 else YELLOW if h["prob"] > 0.4 else GREEN
            st.markdown(f"""
<div class="hist-card">
    <div style="display:flex;justify-content:space-between;align-items:center">
        <div class="hist-route">{h['route']}</div>
        <span style="font-family:var(--mono);font-size:0.72rem;color:{MUTED}">{h['time']}</span>
    </div>
    <div class="hist-meta">
        ✈ {h['airline']} &nbsp;·&nbsp;
        ⏱ <strong style="color:{TEXT}">{h['delay']} min</strong> &nbsp;·&nbsp;
        📈 <strong style="color:{prob_c}">{h['prob']*100:.1f}%</strong> probability &nbsp;·&nbsp;
        💨 {h['wind']} mph wind
    </div>
</div>
""", unsafe_allow_html=True)

        if st.button("🗑 Clear History", use_container_width=False):
            st.session_state.history = []
            st.rerun()

# ════════════════════════════════════════════════════════════════════
# TAB 5 — BOOKMARKS  ← NEW FEATURE
# ════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">🔖 Saved Routes</div>', unsafe_allow_html=True)
    if not st.session_state.bookmarks:
        st.markdown(f"""
<div class="airport-card" style="text-align:center;padding:2rem">
    <div style="font-size:2rem;margin-bottom:8px">🔖</div>
    <div style="color:{SUBMUTED};font-size:0.86rem">
        No bookmarks yet.<br>Click <strong style="color:{ACCENT}">Bookmark Route</strong> in the AI Prediction tab.
    </div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("**Your saved routes:**")
        pills = " ".join([f'<span class="bm-pill">✈ {bm}</span>' for bm in st.session_state.bookmarks])
        st.markdown(f'<div style="margin:10px 0">{pills}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-title">⚡ Quick Predict Saved Route</div>', unsafe_allow_html=True)
        selected_bm = st.selectbox("Select a bookmarked route", st.session_state.bookmarks)

        if st.button("⚡ Quick Predict This Route", use_container_width=True):
            parts = selected_bm.split(" → ")
            o_idx = ORIGIN_CODES.index(parts[0]) if parts[0] in ORIGIN_CODES else 0
            d_idx = DEST_CODES.index(parts[1])   if len(parts)>1 and parts[1] in DEST_CODES else 0
            inp   = np.array([[0, o_idx, d_idx, 1200, 14, now.month, 20]])
            inp_s = scaler.transform(inp)
            qd    = max(0, float(reg_model.predict(inp_s)[0]))
            qp    = float(clf_model.predict_proba(inp_s)[0][1])
            qc    = RED if qp > 0.7 else YELLOW if qp > 0.4 else GREEN
            st.markdown(f"""
<div class="airport-card" style="border-color:{qc}44">
    <div style="display:flex;justify-content:space-between;align-items:center">
        <div class="airport-code" style="font-size:1.1rem">{selected_bm}</div>
        <span class="risk-badge {'risk-high' if qp>0.7 else 'risk-medium' if qp>0.4 else 'risk-low'}">
            {'HIGH RISK' if qp>0.7 else 'MODERATE' if qp>0.4 else 'LOW RISK'}
        </span>
    </div>
    <div style="margin-top:10px;font-family:var(--mono);font-size:0.85rem;color:{SUBMUTED}">
        Predicted delay: <strong style="color:{TEXT}">{qd:.0f} min</strong> &nbsp;·&nbsp;
        Probability: <strong style="color:{qc}">{qp*100:.1f}%</strong>
    </div>
</div>
""", unsafe_allow_html=True)

        if st.button("🗑 Clear All Bookmarks", use_container_width=False):
            st.session_state.bookmarks = []
            st.rerun()