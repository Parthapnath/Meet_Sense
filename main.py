import hashlib
import time
import streamlit as st

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import generate_title, generate_summary
from core.extractor import extract_action_items
from core.vector_engine import load_vector_store, build_vector_store
from core.rag_engine import load_rag_chain, ask

st.set_page_config(page_title="Meet Sense", page_icon="🎙️", layout="wide")

STEPS = [
    "Audio processing",
    "Transcription",
    "Title generation",
    "Summarisation",
    "Extraction",
    "Vector store / RAG build",
]
ICONS = {"pending": "⚪", "active": "🟡", "done": "🟢"}

# ---- session state ----------------------------------------------------
if "step_status" not in st.session_state:
    st.session_state.step_status = ["pending"] * len(STEPS)
if "result" not in st.session_state:
    st.session_state.result = None
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

sidebar_slot = st.sidebar.empty()


def video_id_for(source: str) -> str:
    """Stable short key for a source, used to cache its vector store on disk."""
    return hashlib.md5(source.encode("utf-8")).hexdigest()[:12]


def render_progress():
    with sidebar_slot.container():
        st.subheader("Pipeline")
        for name, status in zip(STEPS, st.session_state.step_status):
            st.write(f"{ICONS[status]} {name}")


def set_step(i: int, status: str):
    st.session_state.step_status[i] = status
    render_progress()


render_progress()

# ---- main UI ------------------------------------------------------------
st.title("🎙️ Meet Sense")
st.caption("Paste a YouTube link or a local audio/video file path. Get a transcript, "
           "summary, action items, and a chat interface over the content.")

source = st.text_input("YouTube URL or local file path")
translate = st.checkbox("Translate to English while transcribing (non-English audio)", value=False)

if st.button("Analyse", type="primary") and source:
    st.session_state.step_status = ["pending"] * len(STEPS)
    video_id = video_id_for(source)

    with st.spinner("Running pipeline..."):
        set_step(0, "active")
        chunks = process_input(source)
        set_step(0, "done")

        set_step(1, "active")
        transcript = transcribe_all(chunks, translate=translate)
        set_step(1, "done")

        set_step(2, "active")
        title = generate_title(transcript)
        set_step(2, "done")
        time.sleep(1.2)

        set_step(3, "active")
        summary = generate_summary(transcript)
        set_step(3, "done")
        time.sleep(1.2)

        set_step(4, "active")
        extracted = extract_action_items(transcript)
        set_step(4, "done")

        set_step(5, "active")
        # try to reuse an existing store for this video before rebuilding
        vector_store = load_vector_store(video_id) or build_vector_store(transcript, video_id)
        rag_chain = load_rag_chain(vector_store)
        set_step(5, "done")

    st.session_state.result = {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "extracted": extracted,
    }
    st.session_state.rag_chain = rag_chain
    st.session_state.chat_history = []

# ---- results (persist across reruns via session_state, per report Q16) --
if st.session_state.result:
    result = st.session_state.result
    st.header(result["title"])

    st.subheader("Summary")
    st.write(result["summary"])

    col1, col2, col3 = st.columns(3)
    extracted = result["extracted"]
    with col1:
        st.subheader("✅ Action items")
        for item in extracted["action_items"] or ["None found"]:
            st.write(f"- {item}")
    with col2:
        st.subheader("📌 Key decisions")
        for item in extracted["key_decisions"] or ["None found"]:
            st.write(f"- {item}")
    with col3:
        st.subheader("❓ Open questions")
        for item in extracted["open_questions"] or ["None found"]:
            st.write(f"- {item}")

    with st.expander("Full transcript"):
        st.write(result["transcript"])

    st.subheader("💬 Chat with this video")
    for role, msg in st.session_state.chat_history:
        st.chat_message(role).write(msg)

    question = st.chat_input("Ask something about the transcript...")
    if question and st.session_state.rag_chain:
        st.session_state.chat_history.append(("user", question))
        st.chat_message("user").write(question)
        answer = ask(st.session_state.rag_chain, question)
        st.session_state.chat_history.append(("assistant", answer))
        st.chat_message("assistant").write(answer)
