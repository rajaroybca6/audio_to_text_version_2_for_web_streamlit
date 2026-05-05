import streamlit as st
import tempfile
import os
import time
import json
from datetime import datetime
from pydub import AudioSegment
from faster_whisper import WhisperModel
from utils.transcriber import load_model, transcribe_with_language, split_audio
from utils.helpers import format_duration, estimate_time, get_settings

st.set_page_config(page_title="Transcribe Audio", page_icon="🎧", layout="centered")

# ── All 99 Whisper-supported languages ───────────────────────────────────────
ALL_LANGUAGES = {
    "Auto Detect":  None,
    "Afrikaans":    "af", "Albanian":    "sq", "Amharic":     "am",
    "Arabic":       "ar", "Armenian":    "hy", "Azerbaijani": "az",
    "Bashkir":      "ba", "Basque":      "eu", "Belarusian":  "be",
    "Bengali":      "bn", "Bosnian":     "bs", "Breton":      "br",
    "Bulgarian":    "bg", "Burmese":     "my", "Catalan":     "ca",
    "Chinese":      "zh", "Croatian":    "hr", "Czech":       "cs",
    "Danish":       "da", "Dutch":       "nl", "English":     "en",
    "Estonian":     "et", "Faroese":     "fo", "Finnish":     "fi",
    "French":       "fr", "Galician":    "gl", "Georgian":    "ka",
    "German":       "de", "Greek":       "el", "Gujarati":    "gu",
    "Haitian Creole":"ht","Hausa":       "ha", "Hawaiian":    "haw",
    "Hebrew":       "he", "Hindi":       "hi", "Hungarian":   "hu",
    "Icelandic":    "is", "Indonesian":  "id", "Italian":     "it",
    "Japanese":     "ja", "Javanese":    "jw", "Kannada":     "kn",
    "Kazakh":       "kk", "Khmer":       "km", "Korean":      "ko",
    "Lao":          "lo", "Latin":       "la", "Latvian":     "lv",
    "Lingala":      "ln", "Lithuanian":  "lt", "Luxembourgish":"lb",
    "Macedonian":   "mk", "Malagasy":    "mg", "Malay":       "ms",
    "Malayalam":    "ml", "Maltese":     "mt", "Maori":       "mi",
    "Marathi":      "mr", "Mongolian":   "mn", "Nepali":      "ne",
    "Norwegian":    "no", "Nynorsk":     "nn", "Occitan":     "oc",
    "Pashto":       "ps", "Persian":     "fa", "Polish":      "pl",
    "Portuguese":   "pt", "Punjabi":     "pa", "Romanian":    "ro",
    "Russian":      "ru", "Sanskrit":    "sa", "Serbian":     "sr",
    "Shona":        "sn", "Sindhi":      "sd", "Sinhala":     "si",
    "Slovak":       "sk", "Slovenian":   "sl", "Somali":      "so",
    "Spanish":      "es", "Sundanese":   "su", "Swahili":     "sw",
    "Swedish":      "sv", "Tagalog":     "tl", "Tajik":       "tg",
    "Tamil":        "ta", "Tatar":       "tt", "Telugu":      "te",
    "Thai":         "th", "Tibetan":     "bo", "Turkish":     "tr",
    "Turkmen":      "tk", "Ukrainian":   "uk", "Urdu":        "ur",
    "Uzbek":        "uz", "Vietnamese":  "vi", "Welsh":       "cy",
    "Yiddish":      "yi", "Yoruba":      "yo",
}

LANGUAGE_FLAGS = {
    "en":"🇬🇧","it":"🇮🇹","es":"🇪🇸","fr":"🇫🇷","de":"🇩🇪","pt":"🇵🇹",
    "zh":"🇨🇳","ja":"🇯🇵","ar":"🇸🇦","hi":"🇮🇳","ko":"🇰🇷","ru":"🇷🇺",
    "nl":"🇳🇱","pl":"🇵🇱","tr":"🇹🇷","uk":"🇺🇦","sv":"🇸🇪","fi":"🇫🇮",
    "da":"🇩🇰","no":"🇳🇴","cs":"🇨🇿","sk":"🇸🇰","ro":"🇷🇴","hu":"🇭🇺",
    "el":"🇬🇷","he":"🇮🇱","th":"🇹🇭","vi":"🇻🇳","id":"🇮🇩","ms":"🇲🇾",
    "bn":"🇧🇩","ur":"🇵🇰","fa":"🇮🇷","ta":"🇮🇳","te":"🇮🇳","ml":"🇮🇳",
    "gu":"🇮🇳","pa":"🇮🇳","mr":"🇮🇳","sr":"🇷🇸","hr":"🇭🇷","bg":"🇧🇬",
    "sl":"🇸🇮","sk":"🇸🇰","lt":"🇱🇹","lv":"🇱🇻","et":"🇪🇪","af":"🇿🇦",
    "sw":"🇰🇪","ka":"🇬🇪","am":"🇪🇹","az":"🇦🇿","kk":"🇰🇿","uz":"🇺🇿",
    "hy":"🇦🇲","mn":"🇲🇳","my":"🇲🇲","km":"🇰🇭","lo":"🇱🇦","si":"🇱🇰",
    "cy":"🏴󠁧󠁢󠁷󠁬󠁳󠁿","gl":"🇪🇸","eu":"🇪🇸","ca":"🇪🇸","tl":"🇵🇭","mi":"🇳🇿",
}

LANG_NAMES = list(ALL_LANGUAGES.keys())

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🎙️ Audio to Text")
st.sidebar.markdown("---")
st.sidebar.page_link("app.py",               label="🏠 Home")
st.sidebar.page_link("pages/1_transcribe.py", label="🎧 Transcribe Audio")
st.sidebar.page_link("pages/2_history.py",    label="📋 Transcript History")
st.sidebar.page_link("pages/3_settings.py",   label="⚙️ Settings")

saved = get_settings()

with st.sidebar:
    st.markdown("---")
    st.header("⚙️ Transcription Settings")

    model_size = st.selectbox(
        "Whisper Model",
        ["tiny", "base", "small", "medium", "large-v2"],
        index=["tiny", "base", "small", "medium", "large-v2"].index(saved.get("model_size", "base")),
    )
    compute_type = st.selectbox(
        "Compute Type", ["int8", "float32"],
        index=["int8", "float32"].index(saved.get("compute_type", "int8")),
        help="'int8' is 2–3x faster on CPU.",
    )

    st.markdown("**🌍 Language(s)**")
    st.caption("Select one or multiple languages spoken in your audio.")

    # Quick-pick popular languages
    popular = ["Auto Detect","English","Hindi","Italian","Spanish","French",
               "German","Arabic","Chinese","Japanese","Portuguese","Russian",
               "Korean","Turkish","Vietnamese","Thai","Indonesian","Bengali"]

    selected_languages = st.multiselect(
        "Select Language(s)",
        options=LANG_NAMES,
        default=saved.get("selected_languages", ["Auto Detect"]),
        help="Choose 'Auto Detect' to let Whisper figure it out, or pick specific languages.",
    )

    if not selected_languages:
        selected_languages = ["Auto Detect"]

    chunk_minutes = st.slider("Chunk size (minutes)", 5, 30, saved.get("chunk_minutes", 15))

    st.markdown("---")
    st.markdown("**Selected:**")
    for lang in selected_languages:
        code = ALL_LANGUAGES.get(lang)
        flag = LANGUAGE_FLAGS.get(code, "🌐") if code else "🔍"
        st.markdown(f"{flag} {lang}")

# ── Resolve language code ─────────────────────────────────────────────────────
# If Auto Detect is selected → pass None (whisper auto-detects)
# If single language → pass that code
# If multiple → pass None (let whisper detect per chunk) but note preference
if "Auto Detect" in selected_languages or len(selected_languages) == 0:
    lang_code = None
    lang_hint = "Auto Detect"
elif len(selected_languages) == 1:
    lang_code = ALL_LANGUAGES[selected_languages[0]]
    lang_hint = selected_languages[0]
else:
    # Multiple languages selected — use Auto Detect (Whisper handles per-segment)
    lang_code = None
    lang_hint = " + ".join(selected_languages)

# ── Helper: save history ──────────────────────────────────────────────────────
def save_history(filename, duration_ms, model_size, lang_hint, full_text, detected_lang):
    history_path = "data/history.json"
    os.makedirs("data", exist_ok=True)
    history = []
    if os.path.exists(history_path):
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    history = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            import shutil
            shutil.copy(history_path, history_path + ".bak")
            history = []
    history.append({
        "filename":      filename,
        "date":          datetime.now().strftime("%Y-%m-%d %H:%M"),
        "duration":      format_duration(duration_ms),
        "model":         model_size,
        "language":      lang_hint,
        "detected_lang": detected_lang,
        "words":         len(full_text.split()),
        "transcript":    full_text,
    })
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# ── Helper: show results ──────────────────────────────────────────────────────
def show_results(full_text, duration_ms, elapsed, detected_lang, filename, lang_hint):
    st.markdown("---")
    st.subheader("📝 Transcript")

    # Language badges
    col_badges = st.columns([2, 2])
    detected_flag = LANGUAGE_FLAGS.get(detected_lang, "🌐") if detected_lang else "🌐"
    detected_name = next((k for k, v in ALL_LANGUAGES.items() if v == detected_lang), detected_lang or "Unknown")

    with col_badges[0]:
        st.markdown(
            f"<div style='background:#e8f4f8;border:1px solid #bee3f8;border-radius:20px;"
            f"padding:5px 14px;font-size:13px;display:inline-block'>"
            f"🗣️ <b>Detected:</b> {detected_flag} {detected_name}</div>",
            unsafe_allow_html=True,
        )
    with col_badges[1]:
        st.markdown(
            f"<div style='background:#f0fff4;border:1px solid #9ae6b4;border-radius:20px;"
            f"padding:5px 14px;font-size:13px;display:inline-block'>"
            f"⚙️ <b>Mode:</b> {lang_hint}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words",      f"{len(full_text.split()):,}")
    c2.metric("Characters", f"{len(full_text):,}")
    c3.metric("Duration",   format_duration(duration_ms))
    c4.metric("Time taken", f"{elapsed}s")

    st.text_area("Full transcript", full_text, height=400)

    base_name = os.path.splitext(filename)[0]
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download .txt", full_text,
                       f"{base_name}_transcript.txt", "text/plain",
                       use_container_width=True)
    d2.download_button(
        "⬇️ Download .md",
        f"# Transcript: {filename}\n\n**Detected Language:** {detected_flag} {detected_name}\n**Mode:** {lang_hint}\n\n{full_text}",
        f"{base_name}_transcript.md", "text/markdown",
        use_container_width=True,
    )

# ── Run transcription ─────────────────────────────────────────────────────────
def run_transcription(audio_bytes, filename, suffix):
    chunk_ms   = chunk_minutes * 60 * 1000
    start_time = time.time()

    with st.status("Working…", expanded=True) as status:
        st.write(f"⏳ Loading **faster-whisper {model_size}** (`{compute_type}`)…")
        model = load_model(model_size, compute_type)
        st.write("✅ Model loaded!")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        st.write("🔍 Analysing audio…")
        audio = AudioSegment.from_file(tmp_path)
        duration_ms = len(audio)
        est = estimate_time(duration_ms, model_size)
        st.write(f"🕐 Duration: **{format_duration(duration_ms)}** — Estimated: **{est}**")
        st.write(f"🌍 Language mode: **{lang_hint}**")

        full_text     = ""
        detected_lang = None

        if duration_ms <= chunk_ms:
            st.write("📝 Transcribing…")
            full_text, detected_lang = transcribe_with_language(tmp_path, model, lang_code)
        else:
            chunks = split_audio(audio, chunk_ms)
            n = len(chunks)
            st.write(f"✂️ Split into **{n} chunks** of {chunk_minutes} min…")
            progress    = st.progress(0)
            placeholder = st.empty()

            for i, chunk in enumerate(chunks):
                placeholder.write(f"📝 Transcribing chunk **{i+1} / {n}**…")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as c:
                    chunk.set_frame_rate(16000).set_channels(1).export(c.name, format="wav")
                    chunk_text, chunk_lang = transcribe_with_language(c.name, model, lang_code)
                    if detected_lang is None:
                        detected_lang = chunk_lang
                    full_text += chunk_text + " "
                    os.unlink(c.name)
                progress.progress((i + 1) / n)

            placeholder.write("✅ All chunks done!")

        os.unlink(tmp_path)
        elapsed = round(time.time() - start_time)
        status.update(label=f"✅ Done in {elapsed}s!", state="complete")

    full_text = full_text.strip()
    save_history(filename, duration_ms, model_size, lang_hint, full_text, detected_lang)
    show_results(full_text, duration_ms, elapsed, detected_lang, filename, lang_hint)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════════
st.title("🎧 Transcribe Audio")

# Show active language selection banner
if selected_languages:
    badges = ""
    for lang in selected_languages[:8]:
        code = ALL_LANGUAGES.get(lang)
        flag = LANGUAGE_FLAGS.get(code, "🌐") if code else "🔍"
        badges += f"<span style='background:#EDF2FF;border:1px solid #C5D2F6;border-radius:12px;padding:2px 10px;margin:2px;font-size:13px;display:inline-block'>{flag} {lang}</span>"
    st.markdown(
        f"<div style='margin-bottom:12px'><b>🌍 Active Language(s):</b> {badges}</div>",
        unsafe_allow_html=True,
    )

tab1, tab2 = st.tabs(["📁 Upload Audio File", "🎤 Record from Microphone"])

# ── Tab 1: Upload ─────────────────────────────────────────────────────────────
with tab1:
    uploaded_file = st.file_uploader(
        "Upload audio file",
        type=["mp3", "mp4", "wav", "m4a", "ogg", "flac", "webm"],
    )

    if uploaded_file:
        st.audio(uploaded_file, format=uploaded_file.type)
        file_size_mb = uploaded_file.size / (1024 * 1024)
        st.info(f"📁 **{uploaded_file.name}** — {file_size_mb:.1f} MB")

        if st.button("🚀 Start Transcription", use_container_width=True, type="primary", key="btn_upload"):
            run_transcription(uploaded_file.read(), uploaded_file.name,
                              os.path.splitext(uploaded_file.name)[-1])
    else:
        st.markdown(
            """<div style='text-align:center;padding:3rem;border:2px dashed #ccc;
               border-radius:12px;color:#888;'>
               <h3>👆 Upload an audio file to get started</h3>
               <p>MP3 · WAV · M4A · OGG · FLAC · WEBM</p></div>""",
            unsafe_allow_html=True,
        )

# ── Tab 2: Microphone ─────────────────────────────────────────────────────────
with tab2:
    st.markdown("🎤 Record your voice directly from the browser, then transcribe it.")
    st.info("ℹ️ Click the mic button to start/stop recording.")

    if hasattr(st, "audio_input"):
        audio_recording = st.audio_input("🎙️ Click to record")

        if audio_recording is not None:
            st.audio(audio_recording)
            st.success("✅ Recording captured!")

            if st.button("🚀 Transcribe Recording", use_container_width=True, type="primary", key="btn_record"):
                rec_filename = f"recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                run_transcription(audio_recording.read(), rec_filename, ".wav")
    else:
        st.error(f"❌ Your Streamlit version does not support mic recording.")
        st.markdown("**Please stop the app, upgrade Streamlit, then restart:**")
        st.code("pip install --upgrade streamlit --user", language="bash")
        st.code("python -m streamlit run app.py", language="bash")
