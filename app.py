import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ==========================================
# 1. การตั้งค่าหน้าเว็บ & UI Design (Dark Obsidian & Cyber Gold)
# ==========================================
st.set_page_config(
    page_title="OmniWealth | Multi-Asset Investment Analyzer",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;600;700&family=Prompt:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif;
        color: #E2E8F0;
    }
    .stApp {
        background: radial-gradient(circle at top right, #111827 0%, #070B14 70%);
    }
    section[data-testid="stSidebar"] {
        background-color: #0B1120;
        border-right: 1px solid #1E293B;
    }
    /* Live Ticker Bar */
    .ticker-bar {
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid #1E293B;
        border-bottom: 2px solid #D4AF37;
        border-radius: 10px;
        padding: 10px 18px;
        margin-bottom: 1.2rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
    }
    .pos { color: #10B981; font-weight: 700; }
    .neg { color: #EF4444; font-weight: 700; }
    
    /* Hero Terminal Header */
    .hero-terminal {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 41, 59, 0.88) 100%);
        border: 1px solid rgba(212, 175, 55, 0.4);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
        border-radius: 16px;
        padding: 1.8rem 2.2rem;
        margin-bottom: 1.5rem;
    }
    .hero-badge {
        background: rgba(212, 175, 55, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(212, 175, 55, 0.5);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.76rem;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.8px;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FFFFFF 0%, #FDE68A 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.5rem 0 0.25rem 0;
    }
    /* KPI Cards */
    .kpi-box {
        background: rgba(15, 23, 42, 0.78);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-top: 3px solid #D4AF37;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        height: 100%;
    }
    .kpi-label {
        color: #94A3B8;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .kpi-number {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0.25rem 0;
    }
    /* Alert Box (MDD & Boundary Warning) */
    .mdd-warning-box {
        background: linear-gradient(90deg, rgba(127, 29, 29, 0.35) 0%, rgba(15, 23, 42, 0.92) 100%);
        border-left: 5px solid #EF4444;
        border-top: 1px solid rgba(239, 68, 68, 0.3);
        border-right: 1px solid rgba(239, 68, 68, 0.3);
        border-bottom: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        color: #FECACA;
        margin-top: 1rem;
    }
    .boundary-box {
        background: rgba(120, 53, 15, 0.3);
        border-left: 5px solid #F59E0B;
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        color: #FDE68A;
        margin-top: 0.8rem;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Live Price Terminal Ticker (จำลองราคากระดานสินทรัพย์ทั่วโลก)
# ==========================================
st.markdown("""
<div class="ticker-bar">
    <span>🟢 <b>OMNIWEALTH LIVE FEED</b></span>
    <span>MSCI WORLD: <b>3,842.15</b> <span class="pos">▲ +1.18%</span></span>
    <span>BKK PRIME CONDO: <b>฿192,500/ตร.ม.</b> <span class="pos">▲ +0.35%</span></span>
    <span>GOLD & GEMS: <b>$2,748.40</b> <span class="pos">▲ +0.82%</span></span>
    <span>HERMÈS / ROLEX IDX: <b>1,640.80</b> <span class="neg">▼ -0.41%</span></span>
    <span>THAI AMULET BLUE-CHIP: <b>IDX 418.5</b> <span class="pos">▲ +0.65%</span></span>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 3. ฐานข้อมูลจำลอง 60 เดือน (8 หมวดสินทรัพย์ ครอบคลุม 4 กลุ่มหลัก)
# ==========================================
ASSETS_60M = [
    {"asset": "หุ้นโลก & กองทุนดัชนี (Global Equities)", "group": "การเงิน (Financial)", "cagr": 11.2, "volatility": 16.4, "mdd": -26.5, "liquidity": 9.8, "liq_desc": "สูงมาก (T+1 / T+2)", "price": "$3,842.15"},
    {"asset": "พันธบัตร & ตราสารหนี้ (Bonds & Fixed Income)", "group": "การเงิน (Financial)", "cagr": 4.1, "volatility": 5.2, "mdd": -7.8, "liquidity": 9.5, "liq_desc": "สูง (T+1)", "price": "$103.20"},
    {"asset": "คอนโดมิเนียมทำเลศักยภาพ (Prime Condo)", "group": "อสังหาริมทรัพย์ (Real Estate)", "cagr": 6.8, "volatility": 8.9, "mdd": -14.5, "liquidity": 3.2, "liq_desc": "ต่ำ (3-12 เดือน)", "price": "฿192,500/ตร.ม."},
    {"asset": "กองทรัสต์อสังหาฯ โลก (Global REITs)", "group": "อสังหาริมทรัพย์ (Real Estate)", "cagr": 8.4, "volatility": 14.2, "mdd": -22.0, "liquidity": 8.9, "liq_desc": "สูง (ซื้อขายผ่านตลาด)", "price": "$1,415.00"},
    {"asset": "จิวเวลรี่ & ทองคำแท่ง (Diamonds & Gold)", "group": "จิวเวลรี่ (Jewelry)", "cagr": 8.2, "volatility": 11.5, "mdd": -15.4, "liquidity": 7.4, "liq_desc": "ปานกลาง-สูง (ขึ้นกับใบเซอร์)", "price": "$2,748.40/oz"},
    {"asset": "กระเป๋าแบรนด์เนมหายาก (Luxury Handbags)", "group": "ของสะสม (Collectibles)", "cagr": 9.5, "volatility": 15.8, "mdd": -24.0, "liquidity": 5.2, "liq_desc": "ปานกลาง (ตลาดรองเฉพาะกลุ่ม)", "price": "฿485,000/ใบ"},
    {"asset": "นาฬิกาหรูระดับสะสม (Luxury Watches)", "group": "ของสะสม (Collectibles)", "cagr": 10.4, "volatility": 17.6, "mdd": -29.5, "liquidity": 5.6, "liq_desc": "ปานกลาง (ตลาดประมูล/ดีลเลอร์)", "price": "฿540,000/เรือน"},
    {"asset": "พระเครื่องยอดนิยม & ของสะสม (Rare Amulets)", "group": "ของสะสม (Collectibles)", "cagr": 11.8, "volatility": 21.5, "mdd": -35.0, "liquidity": 2.4, "liq_desc": "ต่ำมาก (ต้องอาศัยผู้เชี่ยวชาญ)", "price": "IDX 418.5"}
]
df_assets = pd.DataFrame(ASSETS_60M)

# สัดส่วนการจัดสรรเงินลงทุน 4 แผน (Plan A, Plan B, Plan C, Plan D)
PLAN_ALLOCATIONS = {
    "Plan A: Conservative Shield (เน้นรักษาเงินต้นและสภาพคล่อง)": [15, 50, 5, 10, 12, 3, 3, 2],
    "Plan B: Moderate Multi-Asset (สมดุลการเงินและอสังหาฯ)": [30, 25, 12, 10, 10, 5, 5, 3],
    "Plan C: Growth & Lifestyle Alpha (เติบโตผสมสินทรัพย์หรู)": [38, 10, 10, 10, 10, 8, 8, 6],
    "Plan D: High-Conviction Collectibles (เชิงรุกและของสะสมหายาก)": [35, 5, 8, 7, 10, 12, 13, 10]
}

# ==========================================
# 4. สร้างข้อมูลจำลอง 1,000 แถว x 6 คอลัมน์ & ฝึกสอน Pipeline (ป้องกัน Data Leakage)
# ==========================================
@st.cache_resource
def train_ml_pipeline():
    """ฝึกสอนโมเดลตามสไลด์ที่ 4-6: 1,000 แถว x 6 คอลัมน์, Split 80/20, StandardScaler ใน Pipeline"""
    np.random.seed(42)
    n_samples = 1000
    
    age = np.random.randint(22, 68, n_samples)
    capital = np.random.lognormal(mean=13.5, sigma=1.0, size=n_samples).clip(50000, 50000000)
    risk_tolerance = np.random.randint(1, 6, n_samples)      # 1-5
    horizon_years = np.random.randint(1, 25, n_samples)      # 1-25 ปี
    liquidity_need = np.random.randint(1, 6, n_samples)      # 1-5
    collectible_pref = np.random.randint(1, 6, n_samples)    # 1-5

    X = pd.DataFrame({
        'age': age,
        'log_capital': np.log10(capital),
        'risk_tolerance': risk_tolerance,
        'horizon_years': horizon_years,
        'liquidity_need': liquidity_need,
        'collectible_pref': collectible_pref
    })

    # สร้าง Target 4 คลาส (Plan A, B, C, D) ที่มีรอยต่อระหว่าง Plan B และ Plan C ตาม Error Analysis
    latent_score = (
        (risk_tolerance * 2.4)
        + (horizon_years * 0.22)
        + (collectible_pref * 1.15)
        - (liquidity_need * 1.1)
        - (age * 0.04)
        + np.random.normal(0, 1.35, n_samples)  # Noise จำลองความซับซ้อนจริง
    )

    conditions = [
        latent_score < 6.2,
        (latent_score >= 6.2) & (latent_score < 10.5),
        (latent_score >= 10.5) & (latent_score < 14.8),
        latent_score >= 14.8
    ]
    choices = [
        "Plan A: Conservative Shield (เน้นรักษาเงินต้นและสภาพคล่อง)",
        "Plan B: Moderate Multi-Asset (สมดุลการเงินและอสังหาฯ)",
        "Plan C: Growth & Lifestyle Alpha (เติบโตผสมสินทรัพย์หรู)",
        "Plan D: High-Conviction Collectibles (เชิงรุกและของสะสมหายาก)"
    ]
    y = np.select(conditions, choices, default=choices[1])

    # แบ่ง Train 80% / Test 20% (stratify=y) ก่อนทำ Preprocessing เพื่อป้องกัน Data Leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # สร้าง Pipeline (StandardScaler + Logistic Regression)
    pipe_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe_rf = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42))
    ])
    pipe_dummy = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', DummyClassifier(strategy='most_frequent'))
    ])

    pipe_lr.fit(X_train, y_train)
    pipe_rf.fit(X_train, y_train)
    pipe_dummy.fit(X_train, y_train)

    scores = {
        "Baseline (DummyClassifier)": accuracy_score(y_test, pipe_dummy.predict(X_test)) * 100,
        "Random Forest": accuracy_score(y_test, pipe_rf.predict(X_test)) * 100,
        "Logistic Regression (Selected)": accuracy_score(y_test, pipe_lr.predict(X_test)) * 100
    }
    return pipe_lr, scores

model_pipeline, model_benchmarks = train_ml_pipeline()

# ==========================================
# 5. Header & Sidebar (พร้อม Persona Demo 3 กรณีตามสไลด์ที่ 8)
# ==========================================
st.markdown("""
<div class="hero-terminal">
    <span class="hero-badge">INI373 APPLIED ML • MULTI-ASSET INVESTMENT ANALYZER</span>
    <div class="hero-title">💠 OmniWealth Global Multi-Asset & Live Price Terminal</div>
    <div style="color:#94A3B8; font-size:0.96rem;">
        ระบบวิเคราะห์และจัดพอร์ตการลงทุนข้ามสินทรัพย์ 8 หมวดหมู่ (หุ้นโลก • คอนโด • จิวเวลรี่ • กระเป๋า • นาฬิกา • พระเครื่อง) 
        ขับเคลื่อนด้วย Machine Learning Pipeline พร้อมระบบแจ้งเตือนความเสี่ยง Maximum Drawdown
    </div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🎭 สาธิต Persona (สไลด์ที่ 8)")
    st.caption("คลิกเลือกโปรไฟล์นักลงทุนตัวอย่างเพื่อสาธิตสด:")
    col_p1, col_p2, col_p3 = st.columns(3)
    if col_p1.button("1. ทั่วไป"):
        st.session_state.update({"age": 48, "cap": 1500000, "hor": 6, "risk": 2, "liq": 4, "col": 2})
    if col_p2.button("2. เส้นแบ่ง"):
        st.session_state.update({"age": 35, "cap": 2000000, "hor": 10, "risk": 3, "liq": 3, "col": 3})
    if col_p3.button("3. เชิงรุก"):
        st.session_state.update({"age": 29, "cap": 3500000, "hor": 15, "risk": 5, "liq": 2, "col": 5})

    st.divider()
    st.markdown("### ⚙️ โปรไฟล์นักลงทุน (6 Features)")
    u_age = st.slider("1. อายุ (ปี)", 20, 75, st.session_state.get("age", 35))
    u_cap = st.number_input("2. เงินลงทุนตั้งต้น (บาท)", 50000, 100000000, st.session_state.get("cap", 2000000), step=50000)
    u_risk = st.select_slider("3. คะแนนการรับความเสี่ยง (Risk Tolerance)", [1, 2, 3, 4, 5], value=st.session_state.get("risk", 3))
    u_hor = st.slider("4. ระยะเวลาถือครอง (Horizon - ปี)", 1, 25, st.session_state.get("hor", 10))
    u_liq = st.select_slider("5. ความต้องการสภาพคล่อง (1=ถือยาว, 5=ถอนไว)", [1, 2, 3, 4, 5], value=st.session_state.get("liq", 3))
    u_col = st.select_slider("6. ความสนใจสินทรัพย์สะสม/หรู (1-5)", [1, 2, 3, 4, 5], value=st.session_state.get("col", 3))

    st.divider()
    st.caption("🛡️ **Privacy Note:** ระบบประมวลผลแบบ Real-time โดยไม่บันทึกข้อมูลส่วนบุคคล (No PII Stored)")

# ประมวลผลคำทำนายจาก Pipeline
input_features = pd.DataFrame([{
    'age': u_age,
    'log_capital': np.log10(u_cap),
    'risk_tolerance': u_risk,
    'horizon_years': u_hor,
    'liquidity_need': u_liq,
    'collectible_pref': u_col
}])

pred_plan = model_pipeline.predict(input_features)[0]
pred_probs = model_pipeline.predict_proba(input_features)[0]
class_names = model_pipeline.classes_
prob_dict = dict(zip(class_names, pred_probs))

# คำนวณค่าสถิติของพอร์ตที่แนะนำ
weights = np.array(PLAN_ALLOCATIONS[pred_plan]) / 100.0
port_cagr = np.sum(weights * df_assets['cagr'])
port_vol = np.sum(weights * df_assets['volatility']) * 0.80  # ผลของการกระจายความเสี่ยงข้ามสินทรัพย์
port_mdd = np.sum(weights * df_assets['mdd']) * 0.82
port_liq = np.sum(weights * df_assets['liquidity'])
projected_value = u_cap * ((1 + port_cagr / 100) ** u_hor)
mdd_loss_baht = u_cap * (abs(port_mdd) / 100)

# ==========================================
# 6. พื้นที่แสดงผลหลัก (4 Tabs ครบทุกองค์ประกอบโปรเจกต์)
# ==========================================
tab_port, tab_search, tab_eda, tab_ml = st.tabs([
    "🎯 พอร์ตแนะนำ & แจ้งเตือน MDD",
    "🌍 ค้นหาสินทรัพย์ทั่วโลก (8 หมวดหมู่)",
    "📊 วิเคราะห์ข้อมูล EDA (60 เดือน)",
    "🤖 สถาปัตยกรรมโมเดล & Benchmark"
])

# --- TAB 1: PORTFOLIO & MDD ALERT ---
with tab_port:
    st.markdown(f"#### แผนการลงทุนที่ระบบแนะนำ: <span style='color:#FBBF24;'>{pred_plan}</span>", unsafe_allow_html=True)
    
    # ตรวจสอบกรณีอยู่ใกล้เส้นแบ่ง Plan B และ Plan C (ตาม Error Analysis ในสไลด์ที่ 7)
    # ตัวอย่างรูปแบบที่ถูกต้อง (ปรับข้อความหลัง Plan B: ให้ตรงกับโค้ดเดิมของคุณ)
prob_b = prob_dict.get("Plan B: ชื่อแผน", 0)
