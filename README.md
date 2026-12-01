# pixeltutor

A study assistant for handwritten notes, whiteboard photos and textbook pages.
Pages are indexed **as images** (visual "pixel" RAG, no OCR). You ask a question and the right pages come back.
Later phases add AI explanations, quizzes and weak-topic tracking.

Everything is free: open-source models running locally, plus the free tier of Groq (no credit card).

> **Status: Phase 1 of 7 is done.** Indexing and retrieval work from the command line.
> The AI tutor, quizzes, progress tracking and web UI are still being built (see [Roadmap](#roadmap)).

---

## How it works

```
photos / PDFs ──► loader ──► page images (data/uploads)
                                │
                                ▼
                    ColPali-family model (ColSmol on CPU, ColQwen2 on GPU)
                    one vector per image patch ("multivector")
                                │
                                ▼
                    Qdrant, local file DB (data/qdrant), MaxSim search
                                │
question ──► embed question ────┘──► top-k matching pages
```

- **No OCR.** The model reads the page image directly, so handwriting, diagrams and formulas all count.
- **Duplicates are skipped.** Each page is hashed, and a page that is already indexed is never embedded again.
- **One collection per model.** Vectors from different models can't be compared, so each model gets its own collection (for example `pages__colsmol_256m`).

---

## Requirements

- Windows 10/11 (also works on Linux/macOS) with **Python 3.12**
- About 3 GB of free disk space for packages and the model
- No GPU needed. A GPU (or Google Colab) only makes bulk indexing faster.

## Setup (Windows, PowerShell)

```powershell
cd d:\pixeltutor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked, run this once:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# CPU-only PyTorch first (much smaller download than the default build)
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

copy .env.example .env
```

Then open `.env` and fill in your values (see [Configuration](#configuration)).
Retrieval in Phase 1 doesn't need the Groq key yet.

### Getting a free Groq API key (needed from Phase 2)
1. Go to <https://console.groq.com> and sign up. No credit card is needed.
2. Open **API Keys**, click **Create API Key**, and copy it.
3. Paste it into `.env` as `GROQ_API_KEY=...`. Never commit `.env`; it is already in `.gitignore`.

---

## Quick start

```powershell
.\.venv\Scripts\Activate.ps1

# 1. Run the tests
pytest -q

# 2. Get sample data: 15 pages of OpenStax College Physics, Ch. 2 (CC BY 4.0)
python scripts\download_samples.py
#    options: --chapter 3   --max-pages 20

# 3. Index the sample pages (the first run downloads the model, ~500 MB)
python scripts\index_folder.py data\samples --subject Physics --chapter "2 Kinematics"

# 4. Ask a question; prints the best-matching pages with scores
python scripts\query.py "what is displacement"
python scripts\query.py "what is acceleration" --top-k 5 --subject Physics
```

### Indexing your own notes
Put your photos (`.jpg`, `.png`, `.webp`, `.bmp`) or PDFs in a folder, then run:

```powershell
python scripts\index_folder.py data\mynotes --subject Biology --chapter "Cells"
```

Running the same command again is safe. Pages that are already indexed are skipped.

Example output of `query.py`:
```
Top 3 page(s) for: 'what is displacement'
  1. score=  8.855  Page 3 of physics_ch2.pdf   id=12d2e16a3cf22bad  ...\data\uploads\12d2e16a3cf22bad.jpg
  2. score=  8.759  Page 5 of physics_ch2.pdf   id=80141d1b4b7dc996  ...
  3. score=  8.234  Page 8 of physics_ch2.pdf   id=215b744217f39abe  ...
```

---

## Configuration

All settings live in `.env` and are read by [config.py](config.py).

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | – | Free key from console.groq.com (needed from Phase 2) |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq vision model. `llama-4-scout` was shut down on 2026-07-17. |
| `LLM_BACKEND` | `groq` | `groq` or `ollama` (local, optional) |
| `OLLAMA_MODEL` | `qwen2.5vl:7b` | Used only when `LLM_BACKEND=ollama` |
| `LLM_MAX_IMAGES` | `3` | Images per LLM request (the Groq model's limit is 3) |
| `EMBED_MODEL` | *(auto)* | Empty means `vidore/colqwen2-v1.0` on GPU, `vidore/colSmol-256M` on CPU |
| `EMBED_BATCH_SIZE` | `4` | Pages embedded per batch |
| `EMBED_LONGEST_EDGE` | `-1` | Page resolution for ColSmol: `-1` = auto (1024 px on CPU), `0` = model default (2048 px) |
| `TOP_K` | `3` | Pages returned per search |

### Speed (measured on a CPU laptop with ColSmol-256M)
| Step | Time |
|---|---|
| Model load (after the first download) | ~6 s |
| Embedding one page, 1024 px | ~6.5 s |
| Embedding one page, 2048 px (model default) | ~21 s |
| Embedding a query | ~0.2 s |
| Qdrant search | < 0.1 s |

Timings are logged on every run (`... took 0.22s`) so you can measure your own machine.

> **Note:** an index built with one model can only be searched with that same model.
> If you index on Colab with ColQwen2, set `EMBED_MODEL=vidore/colqwen2-v1.0` locally too.

---

## Project structure

```
pixeltutor/
  config.py                 settings from .env
  requirements.txt          pinned dependencies
  .env.example              template for .env
  scripts/
    download_samples.py     fetch one OpenStax chapter for testing
    index_folder.py         index a folder of images/PDFs
    query.py                test retrieval from the CLI
  src/
    ingest/loader.py        PDF/photo -> normalized page images + metadata
    ingest/indexer.py       Qdrant collection, batched upsert, skip duplicates, search
    embeddings/colpali.py   model loading, embed_images(), embed_query()
    utils/images.py         resize, base64, hashing
    utils/timing.py         timing logs
    services.py             shared factories for the embedder and index
  tests/                    pytest tests
  data/                     uploads, samples, qdrant DB (gitignored)
```

---

## Roadmap

- [x] **Phase 1:** config, loader, embeddings, indexer, `index_folder.py`, `query.py`
- [ ] **Phase 2:** VisionLLM interface (Groq + optional Ollama), Retriever and Tutor agents, `query.py --answer`
- [ ] **Phase 3:** Quiz agent (MCQ and flashcards) with Pydantic-validated JSON
- [ ] **Phase 4:** SQLite progress tracking, mastery per topic, SM-2 spaced repetition
- [ ] **Phase 5:** LangGraph workflow (router → explain / quiz / revise / progress)
- [ ] **Phase 6:** Streamlit app with Upload, Ask, Quiz, Flashcards and Dashboard tabs
- [ ] **Phase 7:** Colab GPU indexing notebook, `eval_retrieval.py` (Recall@1/@3), final docs

---

## Troubleshooting

- **`Activate.ps1 cannot be loaded`:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- **`Collection ... is empty`:** run `index_folder.py` first, and make sure `EMBED_MODEL` is the same model you indexed with.
- **Indexing is slow:** keep `EMBED_LONGEST_EDGE=-1` on CPU, or bulk-index on Colab (Phase 7).
- **Qdrant "already accessed by another instance":** embedded Qdrant allows only one process at a time. Close other scripts or the app that are using `data/qdrant`.

## Credits

- Sample pages: *OpenStax College Physics*, CC BY 4.0, <https://openstax.org/details/books/college-physics>
- Models: [ColPali / colpali-engine](https://github.com/illuin-tech/colpali) (vidore)
