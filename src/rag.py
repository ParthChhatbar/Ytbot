from __future__ import annotations

import os
import re
from urllib.parse import parse_qs, urlparse
from typing import Any
from uuid import uuid4

import streamlit as st
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ConfigDict, Field
from youtube_transcript_api import YouTubeTranscriptApi


class SimpleVectorStore:
    def __init__(self, docs: list[Document], embeddings: list[list[float]]):
        self.docs = docs
        self.embeddings = embeddings

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        numerator = sum(x * y for x, y in zip(a, b))
        a_norm = sum(x * x for x in a) ** 0.5
        b_norm = sum(x * x for x in b) ** 0.5
        if a_norm == 0 or b_norm == 0:
            return 0.0
        return numerator / (a_norm * b_norm)

    def similarity_search(self, query: str, embedding_model: GoogleGenerativeAIEmbeddings, k: int = 4) -> list[Document]:
        query_embedding = embedding_model.embed_query(query)
        ranked_docs = sorted(
            zip(self.docs, self.embeddings, strict=False),
            key=lambda item: self._cosine_similarity(query_embedding, item[1]),
            reverse=True,
        )
        return [doc for doc, _embedding in ranked_docs[:k]]


class SessionRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: SimpleVectorStore = Field(...)
    embedding_model: GoogleGenerativeAIEmbeddings = Field(...)
    k: int = 4

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        return self.store.similarity_search(query, self.embedding_model, self.k)


def extract_video_id(youtube_url: str) -> str | None:
    parsed = urlparse(youtube_url.strip())
    host = parsed.netloc.lower()

    if "youtu.be" in host:
        candidate = parsed.path.strip("/").split("/")[0]
        return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None

    if "youtube.com" in host:
        query_video_id = parse_qs(parsed.query).get("v", [None])[0]
        if query_video_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", query_video_id):
            return query_video_id

        path_parts = [part for part in parsed.path.split("/") if part]
        if len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed"}:
            candidate = path_parts[1]
            return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None

    pattern = r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})"
    match = re.search(pattern, youtube_url)
    return match.group(1) if match else None


def build_models() -> tuple[GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI]:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("Missing GOOGLE_API_KEY. Add it in your environment or .env file.")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-flash-lite-latest",
        temperature=0.2,
    )
    return embeddings, llm


def load_youtube_transcript(youtube_url: str) -> list[Document]:
    video_id = extract_video_id(youtube_url)
    if not video_id:
        raise ValueError("Invalid YouTube URL. Please paste a valid video link.")

    try:
        transcript_api = YouTubeTranscriptApi()
        fetched_transcript = transcript_api.fetch(video_id, languages=["en", "hi", "en-US", "en-GB"])
        transcript_chunks = fetched_transcript.to_raw_data()
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Transcripts not available for this video.") from exc

    if not transcript_chunks:
        raise ValueError("Transcripts not available for this video.")

    full_transcript = " ".join(
        chunk.get("text", "").strip()
        for chunk in transcript_chunks
        if chunk.get("text", "").strip()
    ).strip()

    if not full_transcript:
        raise ValueError("Transcripts not available for this video.")

    metadata = {
        "source": youtube_url,
        "video_id": video_id,
        "title": f"YouTube video: {video_id}",
    }

    return [Document(page_content=full_transcript, metadata=metadata)]


def split_documents(raw_docs: list[Document], embedding_model: GoogleGenerativeAIEmbeddings) -> list[Document]:
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=250,
    )
    initial_chunks = recursive_splitter.split_documents(raw_docs)

    # Free-tier Gemini embedding quotas are easy to hit when semantic chunking
    # performs additional embedding calls before indexing. Keep a lightweight
    # chunking path by default and cap the number of chunks we embed.
    capped_chunks = initial_chunks[:25]

    if capped_chunks:
        return capped_chunks

    semantic_splitter = SemanticChunker(
        embeddings=embedding_model,
        breakpoint_threshold_type="percentile",
    )
    semantic_docs = semantic_splitter.split_documents(initial_chunks)

    return semantic_docs or initial_chunks


def build_vector_store(docs: list[Document], embedding_model: GoogleGenerativeAIEmbeddings) -> SimpleVectorStore:
    embeddings = embedding_model.embed_documents([doc.page_content for doc in docs])
    return SimpleVectorStore(docs=docs, embeddings=embeddings)


def convert_messages_to_langchain(messages: list[dict[str, str]]) -> list[BaseMessage]:
    history: list[BaseMessage] = []
    for message in messages:
        if message["role"] == "user":
            history.append(HumanMessage(content=message["content"]))
        elif message["role"] == "assistant":
            history.append(AIMessage(content=message["content"]))
    return history


def build_rag_chain(retriever: SessionRetriever, llm: ChatGoogleGenerativeAI):
    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the latest user message into a standalone search query using the chat history when useful.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful YouTube video assistant. Use the provided transcript context to answer. "
                "If the answer is not grounded in the transcript, say that clearly. "
                "When asked to summarize, provide a concise structured summary.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "Transcript context:\n{context}\n\nQuestion: {input}"),
        ]
    )

    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_prompt)
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, qa_chain)


def build_chatbot_for_session(chat_id: str) -> dict[str, Any]:
    session = st.session_state.chat_sessions[chat_id]

    if session.get("chatbot_ready"):
        return {"ok": True, "message": "Already ready."}

    youtube_url = session["youtube_url"]
    if not youtube_url:
        return {"ok": False, "message": "Please provide a YouTube URL first."}

    video_id = extract_video_id(youtube_url)
    session["video_id"] = video_id or str(uuid4())

    try:
        embedding_model, llm = build_models()
        raw_docs = load_youtube_transcript(youtube_url)
        chunks = split_documents(raw_docs, embedding_model)
        vector_store = build_vector_store(chunks, embedding_model)
        retriever = SessionRetriever(store=vector_store, embedding_model=embedding_model, k=4)
        chain = build_rag_chain(retriever, llm)
    except ValueError as exc:
        session["chatbot_ready"] = False
        return {"ok": False, "message": str(exc)}
    except Exception as exc:  # noqa: BLE001
        session["chatbot_ready"] = False
        error_text = str(exc)
        if "429" in error_text or "quota" in error_text.lower():
            return {
                "ok": False,
                "message": (
                    "Gemini free-tier quota exceeded while creating embeddings for this video. "
                    "Wait about a minute and try again, or use a shorter video."
                ),
            }
        return {"ok": False, "message": f"Failed to prepare the chatbot: {exc}"}

    session["embedding_model"] = embedding_model
    session["llm"] = llm
    session["retriever"] = retriever
    session["rag_chain"] = chain
    session["documents"] = chunks
    session["chatbot_ready"] = True
    session["title"] = raw_docs[0].metadata.get("title", "YouTube chat")
    return {"ok": True, "message": "Chatbot ready."}


def generate_answer(chat_id: str, user_query: str) -> str:
    session = st.session_state.chat_sessions[chat_id]
    rag_chain = session["rag_chain"]

    history_messages = convert_messages_to_langchain(session["messages"][:-1])
    result = rag_chain.invoke({"input": user_query, "chat_history": history_messages})
    answer = result["answer"]

    session["messages"].append({"role": "assistant", "content": answer})
    return answer
