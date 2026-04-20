from __future__ import annotations

from uuid import uuid4

import streamlit as st


def initialize_state() -> None:
    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = {}
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = None


def create_chat_session(youtube_url: str) -> str:
    initialize_state()
    chat_id = str(uuid4())
    st.session_state.chat_sessions[chat_id] = {
        "id": chat_id,
        "title": "New YouTube Chat",
        "youtube_url": youtube_url,
        "video_id": None,
        "messages": [],
        "documents": [],
        "embedding_model": None,
        "llm": None,
        "retriever": None,
        "rag_chain": None,
        "chatbot_ready": False,
    }
    return chat_id


def set_active_chat(chat_id: str) -> None:
    st.session_state.active_chat_id = chat_id


def get_active_chat():
    active_chat_id = st.session_state.active_chat_id
    if not active_chat_id:
        return None
    return st.session_state.chat_sessions.get(active_chat_id)
