# YouTube RAG Chatbot

A Streamlit + LangChain app that:

- accepts a YouTube URL on the first page
- fetches transcripts using LangChain's YouTube loader
- returns `Transcripts not available for this video.` when captions cannot be fetched
- performs recursive splitting and semantic chunking
- builds Gemini embeddings and answers with `models/gemini-flash-lite-latest`
- keeps separate chat sessions with memory and a `New Chat` action

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your Gemini API key:

```bash
set GOOGLE_API_KEY=your_gemini_api_key_here
```

Or create a `.env` file from `.env.example`.

4. Run the app:

```bash
streamlit run app.py
```

In this workspace, you can also run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_app.ps1
```

## Notes

- The chat only answers from transcript-backed context.
- If a video has no transcript, the chat page will show a transcript unavailable message.
- Chat memory is stored in Streamlit session state, so each browser session keeps its own chat history.
