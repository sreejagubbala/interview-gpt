# InterviewGPT 🎯

An AI interview coach that reads your resume and runs a mock interview around
your own skills. Each answer gets a score, a model answer and the follow-up an
interviewer would ask.

Built with Streamlit, a RAG question bank, GPT OSS 120B on Groq and Whisper.

## Live demo

<https://interview-gpt-d9kfzsgur2jav8uimkzkyz.streamlit.app>

## Features

- **Resume intelligence** — reads PDF, DOCX and TXT, then extracts skills with
  word-boundary matching (no false hits like "R" inside "your").
- **RAG question bank** — questions come from `Interview_Questions.pdf`, ranked
  by your skills, target role and difficulty. A keyword retriever takes over
  automatically if the embedding backend is unavailable.
- **Four-dimension scoring** — technical accuracy, relevance, clarity and
  completeness, with strengths, gaps and coaching notes as valid JSON.
- **Voice answers** — record in the browser, transcribe with Whisper on Groq.
- **Model answers and follow-ups** — see a stronger answer, then drill into the
  likely follow-up question.
- **Session analytics** — score trend, dimension averages and the weakest area.
- **Downloadable report** — a Markdown report of the whole session.
- **Graceful setup** — no API key does not crash the app; the sidebar explains
  what to add.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # add GROQ_API_KEY
streamlit run app.py
```

Get a free key at <https://console.groq.com/keys>. You can also paste it in the
sidebar instead of using `.env`.

## Project layout

```
app.py               Streamlit UI, session flow and styling
rag.py               PDF question bank, Chroma store, fallback retriever
evaluator.py         Groq scoring prompt, JSON normalisation, Whisper
resume_parser.py     PDF / DOCX / TXT text extraction
skill_extractor.py   Skill list, categories and matching
```

## Deploy

**Best option: Streamlit Community Cloud.** It is free, runs this repo directly
from GitHub and takes secrets in the dashboard.

1. Push this repo to GitHub.
2. Open <https://share.streamlit.io> → **Create app** → pick the repo,
   branch `main` and file `app.py`.
3. **Advanced settings → Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_your_key"
   ```
4. Deploy. The app starts in about a minute; the keyword retriever is used by
   default, so no model download is needed.

Other good options:

| Platform | Why | Watch out |
| --- | --- | --- |
| Streamlit Community Cloud | Free, zero config, native Streamlit | ~1 GB RAM per app |
| Hugging Face Spaces (Streamlit SDK) | Free, public portfolio page, secrets UI | Sleeps when idle |
| Render | Custom domain, always-on option | Free tier spins down |
| Railway / Fly.io | Full control, Docker | Paid beyond small credit |

The default `requirements.txt` leaves out Chroma and sentence-transformers, so
the app fits in 1 GB RAM plans and starts fast. The keyword retriever ranks the
same question bank. Uncomment those packages in `requirements.txt` to turn on
semantic search on a bigger host. Add `packages.txt` only if you later need OS
packages.

## Notes

- The resume is processed in memory for the active session only.
- `.env` and `.streamlit/secrets.toml` are git-ignored.
