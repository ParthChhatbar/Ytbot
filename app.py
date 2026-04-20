from dotenv import load_dotenv
import streamlit as st

from src.state import create_chat_session, initialize_state


load_dotenv()

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    layout="wide",
)

initialize_state()

st.title("YouTube RAG Chatbot")
st.caption("Paste a YouTube link, build a transcript-backed knowledge base, and start chatting.")

with st.container(border=True):
    youtube_url = st.text_input(
        "YouTube video URL",
        placeholder="https://www.youtube.com/watch?v=...",
        key="landing_youtube_url",
    )

    if st.button("Start Chat", type="primary", use_container_width=True):
        if not youtube_url.strip():
            st.error("Please paste a YouTube video URL first.")
        else:
            chat_id = create_chat_session(youtube_url.strip())
            st.session_state.active_chat_id = chat_id
            st.switch_page("pages/1_Chat.py")

st.markdown(
    """
    ### How it works
    - Loads the transcript for the YouTube video with LangChain's YouTube loader.
    - Splits and semantically chunks the transcript.
    - Builds embeddings with Gemini and answers with `models/gemini-flash-lite-latest`.
    - Keeps separate chat sessions so you can start a new conversation any time.
    """
)
