import streamlit as st
import numpy as np
import joblib

# Page config 
st.set_page_config(
    page_title="Smart Nigeria Crop Advisor",
    page_icon="🌾",
    layout="centered",
)

# Styling 
st.markdown("""
<style>
.main { background-color: #f9f7f0; }
.stButton>button {
    background-color: #2e7d32;
    color: white;
    font-size: 16px;
    border-radius: 8px;
    padding: 10px;
}
.stButton>button:hover { background-color: #1b5e20; }
</style>
""", unsafe_allow_html=True)

# Load artefacts
@st.cache_resource
def load_artefacts():
    model   = joblib.load("crop_rf_model.pkl")
    scaler  = joblib.load("crop_scaler.pkl")
    le      = joblib.load("crop_label_encoder.pkl")
    le_az   = joblib.load("le_agrozone.pkl")
    le_soil = joblib.load("le_soil.pkl")
    return model, scaler, le, le_az, le_soil

model, scaler, le, le_agrozone, le_soil = load_artefacts()

# Crop metadata 
CROP_EMOJI = {
    "maize":      "🌽",
    "cassava":    "🟤",
    "yam":        "🍠",
    "sorghum":    "🌾",
    "millet":     "🌿",
    "rice":       "🍚",
    "groundnut":  "🥜",
    "cowpea":     "🫘",
    "soybean":    "🫛",
    "palm_oil":   "🌴",
    "plantain":   "🍌",
    "cocoa":      "🍫",
    "cotton":     "☁️",
    "sesame":     "🌱",
    "watermelon": "🍉",
}

CROP_TIPS = {
    "maize":      "Best planted at the start of the wet season. Needs 60–90 frost-free days to maturity.",
    "cassava":    "Drought-tolerant staple. Can be planted year-round in humid zones. Harvest in 9–12 months.",
    "yam":        "Requires well-drained, loamy soil. Plant yam setts between November–January for a March harvest.",
    "sorghum":    "Excellent dry-season crop. Very drought-tolerant; ideal for Sudan and Sahel Savanna zones.",
    "millet":     "Fastest-maturing grain crop. Harvest in 60–70 days. Thrives in low-rainfall northern zones.",
    "rice":       "Requires flat land or terracing. Upland rice suits Guinea Savanna; swamp rice needs flooded fields.",
    "groundnut":  "Nitrogen-fixing legume — excellent rotation partner with cereals. Plant at start of rains.",
    "cowpea":     "Nitrogen-fixer. Ideal intercrop with maize or sorghum. Tolerates drought after establishment.",
    "soybean":    "High-protein cash crop. Requires rhizobium inoculation for effective nitrogen fixation.",
    "palm_oil":   "Perennial tree crop. Takes 3–4 years to first harvest. Suits Rainforest Coastal zone.",
    "plantain":   "Requires consistent moisture year-round. Propagate via suckers. Harvest in 9–12 months.",
    "cocoa":      "Shade-grown perennial requiring humid rainforest conditions. 3–5 years to first pod.",
    "cotton":     "Plant at start of wet season. Requires integrated pest management. Harvest in 5–6 months.",
    "sesame":     "Very drought-tolerant with minimal inputs needed. Harvest 90–120 days after planting.",
    "watermelon": "Needs warm temperatures and well-drained sandy loam. Ready in 70–90 days.",
}

# Header 
st.title("Smart Crop Recommendation System")
st.markdown("**Powered by Machine Learning · Built for Nigerian Farmers**")
st.markdown("*28 States · 6 Agro-Ecological Zones · 15 Crop Classes · 2,915 Field Records*")
st.markdown("---")

#  Sidebar: Inputs
with st.sidebar:
    st.header("Enter Farm Conditions")
    st.markdown("*Provide your soil test results and location details below*")

    st.subheader("Soil Nutrients")
    N   = st.slider("Nitrogen (N) kg/ha",       0,  100,  50)
    P   = st.slider("Phosphorus (P) kg/ha",      0,   75,  26)
    K   = st.slider("Potassium (K) kg/ha",       0,  200,  72)
    ph  = st.slider("Soil pH",                 4.0,  9.0, 5.9, step=0.1)

    st.subheader("Climate Conditions")
    temp = st.slider("Avg Temperature (°C)",   15,   45,  29)
    hum  = st.slider("Relative Humidity (%)",   5,  100,  52)
    rain = st.slider("Annual Rainfall (mm)",    0, 3500, 900)

    st.subheader("Location & Season")
    agrozone  = st.selectbox("Agro-Ecological Zone", list(le_agrozone.classes_))
    soil_type = st.selectbox("Soil Type",            list(le_soil.classes_))
    season    = st.radio("Growing Season",
                         ["Wet Season (Mar–Oct)", "Dry Season (Nov–Feb)"])

    st.markdown("---")
    predict = st.button("🌱 Recommend Best Crops", type="primary", use_container_width=True)

# Farm Profile Summary
st.subheader("Your Farm Profile")
r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("Nitrogen",    f"{N} kg/ha")
r1c2.metric("Phosphorus",  f"{P} kg/ha")
r1c3.metric("Potassium",   f"{K} kg/ha")
r1c4.metric("Soil pH",     f"{ph}")

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
r2c1.metric("Temperature", f"{temp}°C")
r2c2.metric("Humidity",    f"{hum}%")
r2c3.metric("Rainfall",    f"{rain} mm")
r2c4.metric("Season",      "Wet" if "Wet" in season else "Dry")

st.markdown("---")

# Prediction 
if predict:
    # Encode categorical inputs
    az_enc   = le_agrozone.transform([agrozone])[0]
    soil_enc = le_soil.transform([soil_type])[0]
    seas_enc = 1 if "Wet" in season else 0

    X_in  = np.array([[N, P, K, temp, hum, ph, rain, az_enc, soil_enc, seas_enc]])
    X_sc  = scaler.transform(X_in)
    proba = model.predict_proba(X_in)[0]
    top3  = np.argsort(proba)[::-1][:3]
    medals = ["🥇 1st Choice", "🥈 2nd Choice", "🥉 3rd Choice"]

    st.subheader("🏆 Recommended Crops for Your Farm")

    for rank, idx in enumerate(top3):
        crop  = le.classes_[idx]
        conf  = proba[idx] * 100
        emoji = CROP_EMOJI.get(crop, "🌱")
        tip   = CROP_TIPS.get(crop, "")

        col_l, col_r = st.columns([3, 1])
        col_l.markdown(f"### {medals[rank]}  {emoji}  {crop.replace('_', ' ').title()}")
        col_r.metric("Confidence", f"{conf:.1f}%")
        st.progress(min(conf / 100, 1.0))
        if tip:
            st.caption(f"💡 {tip}")
        st.markdown("---")

    with st.expander("View Full Input Summary"):
        st.json({
            "Nitrogen (kg/ha)":       N,
            "Phosphorus (kg/ha)":     P,
            "Potassium (kg/ha)":      K,
            "Temperature (°C)":       temp,
            "Humidity (%)":           hum,
            "Soil pH":                ph,
            "Rainfall (mm)":          rain,
            "Agro-Ecological Zone":   agrozone,
            "Soil Type":              soil_type,
            "Growing Season":         season,
        })

    st.info(
        "These recommendations are based on 2,915 field survey records from 28 Nigerian states. "
        "They support — but do not replace — advice from a qualified agricultural extension officer."
    )

# Default landing view
else:
    st.info("Fill in your farm conditions in the sidebar, then click **Recommend Best Crops**.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
### How It Works
1. **Measure** your soil N, P, K and pH using a soil test kit or from your extension office
2. **Estimate** average local temperature, humidity and annual rainfall
3. **Select** your agro-ecological zone and soil type
4. **Click** *Recommend Best Crops* to receive your personalised Top-3 crop list
        """)
    with col2:
        st.markdown("""
### 15 Supported Crops
🌽 Maize &nbsp;·&nbsp; 🟤 Cassava &nbsp;·&nbsp; 🍠 Yam &nbsp;·&nbsp; 🌾 Sorghum &nbsp;·&nbsp; 🌿 Millet  
🍚 Rice &nbsp;·&nbsp; 🥜 Groundnut &nbsp;·&nbsp; 🫘 Cowpea &nbsp;·&nbsp; 🫛 Soybean  
🌴 Palm Oil &nbsp;·&nbsp; 🍌 Plantain &nbsp;·&nbsp; 🍫 Cocoa  
☁️ Cotton &nbsp;·&nbsp; 🌱 Sesame &nbsp;·&nbsp; 🍉 Watermelon
        """)

# Footer 
st.markdown("---")
st.caption(
    "Smart Crop Recommendation System"
    "Model: Random Forest (300 trees) · Training data: 2,915 Nigerian field survey records"
)
