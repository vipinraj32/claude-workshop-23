import os
import time
import uuid

import logfire
import requests
import streamlit as st
from dotenv import load_dotenv

# Load .env from the project root
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN")
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

try:
    logfire.configure(token=LOGFIRE_TOKEN)
    # logfire.instrument_requests()  # Disabled: OpenTelemetry requests instrumentation bug on Windows.
    LOGFIRE_STATUS = "Connected & Tracing"
except Exception as e:
    LOGFIRE_STATUS = f"Standby (Error: {e})"

st.set_page_config(page_title="Enterprise Agentic RAG", page_icon="🤖", layout="wide")

AI_AVATAR = "🤖"
USER_AVATAR = "👤"

# --- Session state ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    logfire.info(f"🆕 New chat session created: {st.session_state.session_id}")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar ---
with st.sidebar:
    st.title("🧠 Agent OS")
    st.success(f"Logfire: {LOGFIRE_STATUS}")
    st.info(f"Memory ID: {st.session_state.session_id[:8]}")

    if st.button("🗑️ Clear History & Memory", type="primary", width="stretch"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        logfire.info(f"🧹 Session reset. New session: {st.session_state.session_id}")
        st.rerun()

# --- Main area ---
st.title("🤖 Enterprise Agentic Assistant")

for message in st.session_state.messages:
    avatar = USER_AVATAR if message["role"] == "user" else AI_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about your documentation..."):
    with logfire.span("💬 User Chat Interaction", session_id=st.session_state.session_id, question=prompt):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=AI_AVATAR):
            with st.status("🔍 Agent is thinking...", expanded=True) as status:
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/query",
                        json={"q": prompt, "thread_id": st.session_state.session_id},
                        timeout=60,
                    )
                    response.raise_for_status()
                    data = response.json()

                    for step in data.get("thought_process", []):
                        st.write(f"⚙️ {step}")
                    status.update(label="✅ Answer Synthesized", state="complete", expanded=False)
                except Exception as e:
                    logfire.error(f"❌ Backend request failed: {e}")
                    status.update(label="❌ Connection Failed", state="error")
                    st.error("Backend Offline.")
                    st.stop()

            sources = data.get("sources", [])
            if sources:
                with st.expander("📄 View Retrieved Context (Sources)"):
                    for i, chunk in enumerate(sources):
                        with st.expander(f"Chunk {i+1}: {chunk[:100]}..."):
                            st.write(chunk)

            answer = data.get("answer", "")
            placeholder = st.empty()
            typed = ""
            for char in answer:
                typed += char
                placeholder.markdown(typed + "▌")
                time.sleep(0.005)
            placeholder.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
