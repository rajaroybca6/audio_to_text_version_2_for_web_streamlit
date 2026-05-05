import streamlit as st

st.set_page_config(
    page_title="Audio to Text Converter",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("🎙️ Audio to Text")
st.sidebar.markdown("---")
st.sidebar.markdown("### Navigation")
st.sidebar.page_link("app.py",               label="🏠 Home")
st.sidebar.page_link("pages/1_transcribe.py", label="🎧 Transcribe Audio")
st.sidebar.page_link("pages/2_history.py",    label="📋 Transcript History")
st.sidebar.page_link("pages/3_settings.py",   label="⚙️ Settings")
st.sidebar.markdown("---")
st.sidebar.info("Powered by **faster-whisper**\n\n3–4x faster than original Whisper on CPU")

# ── Home page ─────────────────────────────────────────────────────────────────
st.title("🎙️ Audio to Text Converter")
st.markdown("### Convert any audio file to text — fast, free, and runs locally on your CPU.")
st.markdown("---")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("### 🚀 Fast")
    st.markdown("Uses **faster-whisper** with `int8` quantization — 3–4x faster than original Whisper on CPU.")

with col2:
    st.markdown("### 🔒 Private")
    st.markdown("Everything runs **locally** on your machine. No audio is sent to any server.")

with col3:
    st.markdown("### 🌍 Multilingual")
    st.markdown("Supports **99+ languages** including English, Italian, Spanish, French, and more.")

st.markdown("---")
st.markdown("### 📂 Supported Formats")
cols = st.columns(6)
for col, fmt in zip(cols, ["MP3", "WAV", "M4A", "OGG", "FLAC", "WEBM"]):
    col.markdown(f"<div style='text-align:center; padding:8px; background:#f0f2f6; border-radius:8px;'><b>{fmt}</b></div>", unsafe_allow_html=True)

st.markdown("---")
st.markdown("### ⏱️ Expected Time (CPU, no GPU)")

data = {
    "Model": ["tiny", "base ✅ recommended", "small", "medium", "large-v2"],
    "4-Hour Audio (int8)": ["~15 min", "~30–45 min", "~1–1.5 hrs", "~2–3 hrs", "~4–5 hrs"],
    "Accuracy": ["⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"],
    "RAM Needed": ["~1 GB", "~1 GB", "~2 GB", "~4 GB", "~10 GB"],
}
import pandas as pd
st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("### 👉 Get Started")
if st.button("🎧 Go to Transcribe", use_container_width=True, type="primary"):
    st.switch_page("pages/1_transcribe.py")


    #streamlit run app.py this is for open desk top if issues then read README.MD file for setup
