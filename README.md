# AI MINDS — Hackathon Project

our hackathon project

Badges: ![Python](https://img.shields.io/badge/language-Python-blue) ![Status](https://img.shields.io/badge/status-alpha-yellow)

Table of Contents
- Project Overview
- High-level Features
- How it Works (Architecture)
- Repository Structure (key files)
- Setup & Quickstart
- Environment variables (.env) and .env.example
- Running the Streamlit App
- Tools (detailed)
- Privacy & Security notes
- Troubleshooting
- Contributing
- License

---

## Project Overview

AI MINDS is a multi-tool document-assistant and chatbot prototype built during the hackathon.  
It focuses on:

- Uploading documents (PDF/TXT/DOCX), audio (WAV/MP3), and images for extraction,
- Building short-term and long-term vector memories (Chroma),
- Performing retrieval-augmented generation (RAG) to answer user queries,
- Querying SQL databases using natural language (NL → SQL),
- Calling external web search tools for current information,
- Generating charts automatically from numeric results when helpful,
- Streaming responses to a Streamlit interface.

This repository is Python-based (100% Python).

---

## High-level Features

- Streamlit-based assistant UI (`main_agent.py`) with:
  - File upload, transcription, OCR, and text extraction.
  - Two Chroma stores: short-term (general content) and long-term (personal data).
  - Natural-language database querying (converts NL → SQL → executes).
  - RAG search over both memories to provide contextual answers.
  - Custom tools: audio/image/file/web-search/database utilities.
  - Streaming callback for progressive LLM output in the UI.

- Standalone Chatbot class (`chatbot.py`) that:
  - Uses OpenAI/Google generative APIs (selectable),
  - Can call tools (web search, SQL query) if available,
  - Decides when to produce charts and can extract chart data via structured LLM calls.

---

## How it Works (Architecture)

1. User uploads files via the Streamlit UI (`main_agent.py`).
2. A specific tool extracts text:
   - Documents → file tool
   - Audio → `tools/audio_tool.py` (Whisper)
   - Image → `tools/image_tool.py` (VLM via Ollama)
3. Extracted text is scanned for personal data using a structured LLM prompt.
   - If personal data is detected → store chunks in long-term Chroma (`./chroma_long_term`).
   - Else → store chunks in short-term Chroma (`./chroma_short_term`).
4. For each user query:
   - Perform RAG (similarity search) across both memories to gather context.
   - If the query appears to be database-related and DB is configured, translate NL → SQL and run the query (returns results and optional visualizations).
   - Otherwise, the agent uses available tools (WebSearch, FileProcessor, AudioProcessor, ImageProcessor) and the LLM to answer.
5. Responses stream back to the UI with a Streamlit callback handler.

---

## Repository Structure (key files)

- `main_agent.py` — Streamlit app (AI Document Assistant).
- `chatbot.py` — A modular Chatbot class (tool-calling agent, chart extraction/decision logic).
- `AI MINDS Theme Introduction.pdf` — Presentation/design asset.
- `image.png`, `harvard.wav` — example assets used in testing.
- `tools/` — helper tools:
  - `tools/audio_tool.py` — Whisper transcription.
  - `tools/image_tool.py` — image VLM via Ollama.
  - `tools/web_search_tool.py` — Tavily-powered search (now reads key from env).
  - `tools/database_tool.py` — NL→SQL generator and executor.
  - `tools/fs_tool.py` — filesystem helpers.
- `chroma_long_term/` and `chroma_short_term/` — persistent vector stores (ignored by .gitignore).

---

## Setup & Quickstart

1. Clone:
```bash
git clone https://github.com/chouaieb161/AI-MINDS-HACKATHON.git
cd AI-MINDS-HACKATHON
```

2. Create & activate venv:
```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate      # Windows
```

3. Install dependencies (example; adjust to your project):
```bash
pip install -r requirements.txt
# or
pip install streamlit langchain langchain-ollama langchain-chroma langchain-text-splitters langchain-community plotly pandas python-dotenv whisper ollama tavily
```

4. Create a `.env` from `.env.example`:
```bash
cp .env.example .env
# then edit .env to add your real keys; do NOT commit .env
```

---

## Environment variables (.env)

You must provide API keys as environment variables — do not hard-code them.

Important variables:
- TAVILY_API_KEY — required for web search tool.
- OPENAI_API_KEY — if using OpenAI-based LLMs.
- OLLAMA_HOST — if using a local Ollama server.

We added `.env.example` to show the required variables; copy it to `.env` and fill with real values.

---

## Running the Streamlit App

Start the Streamlit UI:
```bash
streamlit run main_agent.py
```

Sidebar:
- Upload documents, audio, images.
- Configure DB (host/user/password/db/port) for NL→SQL queries.
- Memory status and clear-memory controls.

---

## Tools — Notes

- web_search_tool.py now reads TAVILY_API_KEY from env to avoid committing secrets.
- audio_tool.py loads Whisper (change model size if resources are limited).
- image_tool.py uses Ollama VLM — ensure Ollama is running and OLLAMA_HOST is set if needed.
- database_tool.py uses LangChain community SQL utilities — confirm DB drivers are installed.

---

## Privacy & Security

- .gitignore prevents accidental commits of .env, chroma stores, large assets, model caches.
- Never commit real keys; use `.env` locally or a secret manager.
- Long-term memory may persist personal data — review before using with PII.

---

## Troubleshooting

- If web search raises: "TAVILY_API_KEY is not set" — create `.env` with TAVILY_API_KEY or set the env var.
- Many libraries (Whisper, Ollama) require additional system dependencies (ffmpeg, GPU drivers, etc.).
- If you want, I can also add a `requirements.txt` based on imports detected.

---

## Next steps I can perform for you
- Apply the code change to `tools/web_search_tool.py` and add `.env.example` and the updated README to the repo (commit/PR).
- Create `requirements.txt` by collecting imports I observed.
- Replace other hard-coded keys or improve DB env handling.

Tell me if you want me to push the prepared changes (I will create a branch and open a PR), or if you prefer to apply them locally yourself.
