# 🎙️ Meet Sense

Turn a YouTube link or a local recording into a transcript, an AI-generated summary, extracted action items/decisions/open questions, and a chat interface you can ask questions to — grounded entirely in what was actually said.

Paste a video, click **Analyse**, and get back the equivalent of a mini Notion page + a chatbot for that recording.

## Features

- **YouTube or local file input** — paste a URL or a path to a local audio/video file
- **Speech-to-text** via OpenAI Whisper, running locally (no audio ever leaves your machine)
- **Optional translation** — transcribe non-English audio directly into English
- **AI title + summary** of the whole conversation
- **Structured extraction** — action items, key decisions, and open questions, pulled out as clean lists
- **Chat with the transcript** — ask follow-up questions and get answers grounded only in what was said (Retrieval-Augmented Generation), with no hallucinated details
- **Per-video caching** — re-analysing the same video reuses its existing vector store instead of re-embedding from scratch
- **Live pipeline tracker** in the sidebar so you can see which of the 6 stages is running

## How it works

```
YouTube URL / local file
        │
        ▼
① Audio Processing   — download (yt-dlp) or convert (pydub) → clean 16kHz mono WAV, chunked into 10-min pieces
        │
        ▼
② Transcription       — Whisper turns each chunk into text, stitched into one transcript
        │
        ▼
③ Title Generation    — LLM writes a short descriptive title
        │
        ▼
④ Summarisation       — LLM writes a 4-6 sentence summary
        │
        ▼
⑤ Extraction          — LLM pulls out action items / decisions / open questions as JSON
        │
        ▼
⑥ Vector Store + RAG  — transcript is chunked, embedded, and stored in Chroma so you can chat with it
```

Steps ③–⑥ use an LLM served through [Groq](https://console.groq.com) (free tier, no credit card). Step ⑥'s chat feature is a standard LangChain LCEL RAG chain: `retriever | prompt | llm | StrOutputParser()`. The system prompt explicitly instructs the model to answer **only** from the retrieved transcript chunks and say so when it can't find something, to keep answers grounded rather than hallucinated.

## Tech stack

| Layer | Tool |
|---|---|
| Frontend | Streamlit |
| Video/audio download | yt-dlp |
| Audio handling | pydub |
| Speech-to-text | OpenAI Whisper (local) |
| LLM (title, summary, extraction, chat) | Groq (`openai/gpt-oss-120b`) via `langchain-groq` |
| Orchestration | LangChain (LCEL) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2`, run on CPU |
| Vector database | Chroma, persisted per video |
| Config | python-dotenv |

## Project structure

```
Meet_Sense/
├── main.py                  # Streamlit UI + pipeline orchestration
├── test.py                  # scratch/test entry point
├── Requirements.txt
├── core/
│   ├── transcriber.py       # Whisper speech-to-text
│   ├── summarizer.py        # title + summary generation
│   ├── extractor.py         # action items / decisions / open questions
│   ├── vector_engine.py     # chunking, embeddings, Chroma store (with per-video caching)
│   └── rag_engine.py        # builds the RAG chain, answers questions
└── utils/
    └── audio_processor.py   # download, convert, chunk audio
```

## Setup

1. **Clone the repo and create a virtual environment**
   ```
   git clone https://github.com/Parthapnath/Meet_Sense.git
   cd Meet_Sense
   python -m venv .venv
   .venv\Scripts\Activate.ps1      # Windows PowerShell
   ```

2. **Install dependencies**
   ```
   pip install -r Requirements.txt
   pip install langchain-groq langchain-text-splitters langchain-huggingface langchain-community
   ```

3. **Add your API key**

   Create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_key_here
   ```
   Get a free key at [console.groq.com](https://console.groq.com) — no credit card required.

4. **Run it**
   ```
   streamlit run main.py
   ```
   This opens the app in your browser (usually `http://localhost:8501`).

## Usage

1. Paste a YouTube URL or a local audio/video file path.
2. Tick **Translate to English** if the source audio isn't in English.
3. Click **Analyse** and watch the sidebar pipeline tracker move through all 6 stages.
4. Read the title, summary, and extracted action items/decisions/open questions.
5. Use the chat box at the bottom to ask anything about the video — answers are pulled directly from the transcript.

## Known limitations / possible improvements

- The embedding model downloads once (~90MB) on first run and is cached locally after that.
- Very long recordings (2hr+) are summarised in a single LLM call rather than a map-reduce pass, so extremely long transcripts could push up against context limits.
- No speaker diarization ("who said what") yet.
- No streaming of the chat LLM's response token-by-token.
- Groq's free tier caps requests at 30/minute and 1,000/day — plenty for personal use, but worth knowing if you extend this to multi-user usage.
