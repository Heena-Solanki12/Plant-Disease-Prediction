import os
import json
from PIL import Image

import numpy as np
import tensorflow as tf
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PlantSense AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root / Body ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* dark background */
.stApp {
    background: #0a0e14 !important;
    color: #e2e8f0 !important;
}

/* hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ── Navbar ── */
.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 60px;
    background: rgba(10,14,20,0.85);
    backdrop-filter: blur(16px);
    border-bottom: 1px solid rgba(255,255,255,0.06);
    position: sticky;
    top: 0;
    z-index: 999;
}
.nav-logo {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 20px;
    font-weight: 700;
    color: #fff;
    letter-spacing: 0.3px;
}
.nav-logo span { color: #00e5a0; }
.nav-links {
    display: flex;
    gap: 32px;
}
.nav-links a {
    color: #94a3b8;
    text-decoration: none;
    font-size: 14px;
    font-weight: 500;
    transition: color 0.2s;
}
.nav-links a:hover { color: #fff; }
.nav-btn {
    background: transparent;
    border: 1px solid rgba(255,255,255,0.2);
    color: #fff;
    padding: 9px 22px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
}
.nav-btn:hover {
    background: rgba(255,255,255,0.06);
}

/* ── Hero Section ── */
.hero {
    text-align: center;
    padding: 90px 40px 60px;
    position: relative;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(0,229,160,0.1);
    border: 1px solid rgba(0,229,160,0.25);
    color: #00e5a0;
    padding: 6px 16px;
    border-radius: 100px;
    font-size: 13px;
    font-weight: 500;
    margin-bottom: 28px;
}
.hero-badge::before {
    content: '';
    width: 7px; height: 7px;
    background: #00e5a0;
    border-radius: 50%;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.5; transform: scale(1.5); }
}
.hero h1 {
    font-size: clamp(36px, 5vw, 62px);
    font-weight: 800;
    line-height: 1.15;
    color: #fff;
    margin: 0 0 20px;
}
.hero h1 span { color: #00e5a0; }
.hero p {
    font-size: 17px;
    color: #94a3b8;
    max-width: 580px;
    margin: 0 auto 40px;
    line-height: 1.7;
}

/* ── Upload Card ── */
.upload-section {
    max-width: 860px;
    margin: 0 auto;
    padding: 0 24px 80px;
}
.glass-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 40px;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 48px rgba(0,0,0,0.4);
}
.section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #00e5a0;
    margin-bottom: 14px;
}
.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #fff;
    margin-bottom: 8px;
}
.section-desc {
    font-size: 14px;
    color: #64748b;
    margin-bottom: 28px;
}

/* Streamlit uploader override */
[data-testid="stFileUploader"] {
    background: rgba(0,229,160,0.03) !important;
    border: 2px dashed rgba(0,229,160,0.25) !important;
    border-radius: 14px !important;
    padding: 24px !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(0,229,160,0.5) !important;
}
[data-testid="stFileUploader"] label {
    color: #94a3b8 !important;
    font-size: 14px !important;
}

/* Streamlit button */
.stButton > button {
    background: linear-gradient(135deg, #00e5a0, #00b37e) !important;
    color: #0a0e14 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 13px 36px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 0.3px !important;
    width: 100% !important;
    transition: opacity 0.2s, transform 0.15s !important;
    margin-top: 8px !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}

/* Image containers */
.img-wrapper {
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.07);
    background: rgba(255,255,255,0.02);
}

/* Result card */
.result-card {
    background: rgba(0,229,160,0.07);
    border: 1px solid rgba(0,229,160,0.2);
    border-radius: 14px;
    padding: 24px 28px;
    margin-top: 24px;
    text-align: center;
}
.result-card .result-label {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #00e5a0;
    margin-bottom: 10px;
}
.result-card .result-text {
    font-size: 22px;
    font-weight: 700;
    color: #fff;
    word-break: break-word;
}

/* ── Stats Row ── */
.stats-row {
    display: flex;
    justify-content: center;
    gap: 56px;
    padding: 0 40px 80px;
    flex-wrap: wrap;
}
.stat-item {
    text-align: center;
}
.stat-num {
    font-size: 34px;
    font-weight: 800;
    color: #fff;
    line-height: 1;
}
.stat-num span { color: #00e5a0; }
.stat-label {
    font-size: 13px;
    color: #64748b;
    margin-top: 6px;
    font-weight: 500;
}

/* ── Feature Cards ── */
.features-section {
    padding: 0 60px 80px;
}
.features-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 20px;
    max-width: 1100px;
    margin: 0 auto;
}
.feature-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 28px 26px;
    transition: border-color 0.2s, transform 0.2s;
}
.feature-card:hover {
    border-color: rgba(0,229,160,0.3);
    transform: translateY(-3px);
}
.feature-icon {
    font-size: 26px;
    margin-bottom: 16px;
    display: block;
}
.feature-title {
    font-size: 16px;
    font-weight: 600;
    color: #fff;
    margin-bottom: 8px;
}
.feature-desc {
    font-size: 13px;
    color: #64748b;
    line-height: 1.6;
}

/* ── How It Works ── */
.how-section {
    text-align: center;
    padding: 0 40px 80px;
}
.steps-row {
    display: flex;
    justify-content: center;
    gap: 40px;
    flex-wrap: wrap;
    margin-top: 40px;
    max-width: 860px;
    margin-left: auto;
    margin-right: auto;
}
.step-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    max-width: 180px;
}
.step-num {
    width: 48px; height: 48px;
    border-radius: 50%;
    background: rgba(0,229,160,0.12);
    border: 1px solid rgba(0,229,160,0.3);
    color: #00e5a0;
    font-size: 18px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 14px;
}
.step-title {
    font-size: 14px;
    font-weight: 600;
    color: #fff;
    margin-bottom: 6px;
}
.step-desc {
    font-size: 12px;
    color: #64748b;
    text-align: center;
    line-height: 1.6;
}

/* ── Footer ── */
.footer {
    border-top: 1px solid rgba(255,255,255,0.06);
    padding: 28px 60px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: #475569;
    font-size: 13px;
    flex-wrap: wrap;
    gap: 10px;
}
.footer-logo { color: #00e5a0; font-weight: 700; }

/* Divider */
.divider {
    height: 1px;
    background: rgba(255,255,255,0.06);
    max-width: 900px;
    margin: 0 auto 60px;
}

/* section heading helper */
.center-label { text-align: center; }
.center-label .section-label, .center-label .section-title { text-align: center; }
</style>
""", unsafe_allow_html=True)


# ── Model Loading ───────────────────────────────────────────────────────────────
working_dir = os.path.dirname(os.path.abspath(__file__))
model_path  = f"{working_dir}/trained_model/plant_disease_prediction_model.h5"
model       = tf.keras.models.load_model(model_path)
class_indices = json.load(open(f"{working_dir}/class_indices.json"))


# ── Helper Functions ────────────────────────────────────────────────────────────
def load_and_preprocess_image(image_path, target_size=(224, 224)):
    img = Image.open(image_path).resize(target_size)
    img_array = np.array(img).astype('float32') / 255.
    return np.expand_dims(img_array, axis=0)


def predict_image_class(model, image_path, class_indices):
    preprocessed_img = load_and_preprocess_image(image_path)
    predictions      = model.predict(preprocessed_img)
    idx              = np.argmax(predictions, axis=1)[0]
    return class_indices[str(idx)]


# ═══════════════════════════════════════════════════════════════════════════════
# NAVBAR
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="navbar">
  <div class="nav-logo">🌿 Plant<span>Sense</span></div>
  <div class="nav-links">
    <a href="#">Home</a>
    <a href="#">How it Works</a>
    <a href="#">About</a>
  </div>
  <button class="nav-btn">Get Started</button>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <div class="hero-badge">🌱 AI-Powered Plant Health Analysis</div>
  <h1>Detect Plant Diseases<br><span>Instantly with AI</span></h1>
  <p>Upload a photo of your plant leaf and get an instant, accurate diagnosis powered by deep learning trained on 87,000+ images.</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# UPLOAD CARD  (centered via column trick — only reliable width-limit in ST)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* style the middle upload column as a glass card */
div[data-testid="column"]:nth-of-type(2) > div[data-testid="stVerticalBlock"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 36px 40px 32px !important;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 48px rgba(0,0,0,0.4);
    margin-bottom: 60px;
}
</style>
""", unsafe_allow_html=True)

pad_l, card_col, pad_r = st.columns([1, 4, 1])

with card_col:
    st.markdown("""
    <div class="section-label">📸 Image Analysis</div>
    <div class="section-title">Upload Your Plant Image</div>
    <div class="section-desc">Supports JPG, JPEG and PNG formats. For best results use a clear, well-lit close-up of the affected leaf.</div>
    """, unsafe_allow_html=True)

    uploaded_image = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_image is not None:
        image = Image.open(uploaded_image)

        img_col, res_col = st.columns([1, 1], gap="large")

        with img_col:
            st.markdown('<div class="section-label">🖼️ Preview</div>', unsafe_allow_html=True)
            st.image(image, use_column_width=True)

        with res_col:
            st.markdown('<div class="section-label">🔬 Diagnosis</div>', unsafe_allow_html=True)
            st.markdown("""
            <div style="color:#64748b; font-size:14px; line-height:1.7; margin-bottom:20px;">
              Click <strong style="color:#e2e8f0">Analyze Plant</strong> to run the AI model on
              your uploaded leaf image. Results appear instantly.
            </div>
            """, unsafe_allow_html=True)

            if st.button("🔍  Analyze Plant"):
                with st.spinner("Analyzing…"):
                    prediction = predict_image_class(model, uploaded_image, class_indices)
                clean = prediction.replace("_", " ").title()
                st.markdown(f"""
                <div class="result-card">
                  <div class="result-label">✅ Diagnosis Result</div>
                  <div class="result-text">{clean}</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center; color:#475569; font-size:14px; padding:12px 0 4px;">
          ⬆️ &nbsp; Drag and drop or click above to upload a leaf image
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STATS ROW
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="stats-row">
  <div class="stat-item">
    <div class="stat-num">38<span>+</span></div>
    <div class="stat-label">Disease Classes</div>
  </div>
  <div class="stat-item">
    <div class="stat-num">97<span>%</span></div>
    <div class="stat-label">Accuracy</div>
  </div>
  <div class="stat-item">
    <div class="stat-num">87K<span>+</span></div>
    <div class="stat-label">Training Images</div>
  </div>
  <div class="stat-item">
    <div class="stat-num">&lt;2<span>s</span></div>
    <div class="stat-label">Inference Time</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURES
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="features-section">
  <div class="center-label" style="text-align:center; margin-bottom:36px;">
    <div class="section-label" style="text-align:center;">⚡ Capabilities</div>
    <div class="section-title" style="text-align:center; font-size:28px;">
      Everything You Need to Protect Your Plants
    </div>
  </div>
  <div class="features-grid">
    <div class="feature-card">
      <span class="feature-icon">🧠</span>
      <div class="feature-title">Deep Learning Model</div>
      <div class="feature-desc">ResNet-based CNN trained on the PlantVillage dataset covering 14 crop types.</div>
    </div>
    <div class="feature-card">
      <span class="feature-icon">⚡</span>
      <div class="feature-title">Instant Results</div>
      <div class="feature-desc">Sub-2-second classification so you get answers immediately without any wait.</div>
    </div>
    <div class="feature-card">
      <span class="feature-icon">🌿</span>
      <div class="feature-title">Multi-Crop Support</div>
      <div class="feature-desc">Detects diseases across tomatoes, potatoes, corn, grapes, peppers and more.</div>
    </div>
    <div class="feature-card">
      <span class="feature-icon">🎯</span>
      <div class="feature-title">High Accuracy</div>
      <div class="feature-desc">97%+ validation accuracy ensuring reliable, trustworthy disease identification.</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HOW IT WORKS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="how-section">
  <div class="section-label" style="text-align:center;">🔄 Process</div>
  <div class="section-title" style="text-align:center; font-size:28px;">How It Works</div>
  <div class="steps-row">
    <div class="step-item">
      <div class="step-num">1</div>
      <div class="step-title">Upload Image</div>
      <div class="step-desc">Take or select a clear photo of the affected plant leaf.</div>
    </div>
    <div class="step-item">
      <div class="step-num">2</div>
      <div class="step-title">AI Analysis</div>
      <div class="step-desc">Our deep learning model preprocesses and classifies the image.</div>
    </div>
    <div class="step-item">
      <div class="step-num">3</div>
      <div class="step-title">Get Results</div>
      <div class="step-desc">Receive an instant diagnosis with the identified disease name.</div>
    </div>
    <div class="step-item">
      <div class="step-num">4</div>
      <div class="step-title">Take Action</div>
      <div class="step-desc">Use the result to apply targeted treatment and save your crop.</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="footer">
  <div>🌿 <span class="footer-logo">PlantSense AI</span> — Deep Learning Plant Disease Classifier</div>
  <div>Built with TensorFlow &amp; Streamlit &nbsp;·&nbsp; PlantVillage Dataset</div>
</div>
""", unsafe_allow_html=True)