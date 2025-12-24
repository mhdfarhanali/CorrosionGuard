import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import requests
from PIL import Image

# Import local Ollama chat
from app.ollama_client import ollama_chat


# Page Config
st.set_page_config(
    page_title="CorrosionGuard",
    page_icon="🛠️",
    layout="wide"
)


# Theme
st.markdown("""
<style>
html, body, [class*="css"] {
    background-color: #FFF4E5 !important;
    color: #333 !important;
    font-family: 'Inter', sans-serif !important;
}

.stTabs [data-baseweb="tab-list"] {
    display: flex !important;
    justify-content: center !important;
    gap: 20px !important;
}

.stTabs [data-baseweb="tab"] {
    background-color: #FFE2C2 !important;
    color: #333 !important;
    padding: 13px 32px !important;
    border-radius: 12px !important;
    font-weight: 700;
    border: 2px solid #FFB46A !important;
}

.stTabs [aria-selected="true"] {
    background-color: #FF9F45 !important;
    color: black !important;
}

.stButton>button {
    background-color: #FF8C26 !important;
    color: white !important;
    padding: 0.75rem 1.4rem;
    border-radius: 12px;
    font-weight: 700;
}
.stButton>button:hover {
    background-color: #FF9F4A !important;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border-left: 6px solid #FF8C26;
    margin-bottom: 18px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.12);
}
.metric-title { font-size: 1.15rem; opacity: 0.8; }
.metric-number { font-size: 2.3rem; font-weight: 900; color: #FF6A00; }

.rec-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border-left: 6px solid #00A86B;
    margin-top: 22px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.12);
}
</style>
""", unsafe_allow_html=True)


# API Config - FastAPI Backend For Image

API_URL = "http://localhost:8000/predict"
SEGMENT_URL = "http://localhost:8000"


# Tabs
tab1, tab2 = st.tabs(["🖼 Image Inspection", "💬 Chat Assistant (Ollama)"])


# TAB 1 - Image Inspection

with tab1:

    st.title("🛠️ CorrosionGuard — Engineering Inspection Dashboard")
    st.markdown("#### Deteksi Korosi • Severity • Remaining Life • YOLO Segmentation")

    uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="📸 Input Image", use_column_width=True)

        if st.button("🔍 Run Corrosion Analysis"):

            with st.spinner("Processing image… ⏳"):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

                try:
                    response = requests.post(API_URL, files=files)
                    result = response.json()
                except Exception as e:
                    st.error(f"❌ API Error: {e}")
                    st.stop()

            st.success("✔ Analysis Complete")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 📊 Results")

                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>🔥 Corrosion Area</div>
                    <div class='metric-number'>{result["corrosion_area_percent"]:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>⚠ Severity</div>
                    <div class='metric-number'>{result["severity"].upper()}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>⏳ Remaining Life</div>
                    <div class='metric-number'>{result["remaining_life_years"]:.2f} years</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class='rec-card'>
                    <div style="font-size:1.2rem; font-weight:700;">📝 Recommendation</div>
                    <div>{result["recommendation"]}</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown("### 🖼 Segmented Image")
                if result.get("segmented_image_path"):
                    st.image(f"{SEGMENT_URL}{result['segmented_image_path']}", use_column_width=True)
                else:
                    st.warning("⚠ No segmented image returned.")



# TAB 2 - Chat Assistant (Ollama)

with tab2:

    st.title("💬 CorrosionGuard — Engineering AI Assistant (Local Ollama)")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Tampilkan sejarah chat
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.info(msg["content"])
        else:
            st.success(msg["content"])

    user_text = st.text_input("Ketik pertanyaan Anda…")

    if st.button("Kirim") and user_text.strip():

        st.session_state.chat_history.append({"role": "user", "content": user_text})

        # Kirim ke OLLAMA
        ai_reply = ollama_chat(
            messages=[
                {"role": "system", "content": "You are CorrosionGuard AI — an expert in corrosion and materials engineering."},
                *st.session_state.chat_history
            ],
            model="llama3"
        )

        st.session_state.chat_history.append({"role": "assistant", "content": ai_reply})

        st.experimental_rerun()