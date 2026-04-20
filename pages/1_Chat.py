from dotenv import load_dotenv
import streamlit as st

from src.rag import build_chatbot_for_session, generate_answer
from src.state import create_chat_session, get_active_chat, initialize_state, set_active_chat


load_dotenv()

st.set_page_config(
    page_title="Chat With Video",
    layout="wide",
)

initialize_state()

active_chat = get_active_chat()
if active_chat is None:
    st.warning("Start by adding a YouTube link on the home page.")
    if st.button("Go to Home", use_container_width=True):
        st.switch_page("app.py")
    st.stop()


def handle_new_chat() -> None:
    chat_id = create_chat_session("")
    set_active_chat(chat_id)
    st.switch_page("app.py")


with st.sidebar:
    st.header("Chats")
    if st.button("New Chat", use_container_width=True):
        handle_new_chat()

    for chat in st.session_state.chat_sessions.values():
        label = chat["title"] or "Untitled chat"
        if st.button(label, key=f"chat-{chat['id']}", use_container_width=True):
            set_active_chat(chat["id"])
            st.rerun()

    st.divider()
    st.write("Current video")
    st.code(active_chat["youtube_url"] or "No URL selected")


st.title(active_chat["title"] or "Chat With YouTube Video")

if not active_chat["youtube_url"]:
    st.info("Paste a YouTube URL on the home page to start a transcript-backed chat.")
    if st.button("Open Home", type="primary"):
        st.switch_page("app.py")
    st.stop()


if not active_chat.get("chatbot_ready"):
    with st.spinner("Loading transcript, chunking content, and preparing retrieval..."):
        status = build_chatbot_for_session(active_chat["id"])

    if not status["ok"]:
        st.error(status["message"])
        st.stop()

active_chat = get_active_chat()

for message in active_chat["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask for a summary, key points, or follow-up questions...")

if prompt:
    active_chat["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = generate_answer(active_chat["id"], prompt)
            st.markdown(answer)
