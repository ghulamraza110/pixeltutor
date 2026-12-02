# pixeltutor

A study assistant for handwritten notes, whiteboard photos and textbook pages.
Pages are indexed **as images** (visual "pixel" RAG, no OCR). You ask a question and the right pages come back,
with a step-by-step explanation that cites them. It also makes quizzes and flashcards from your pages, tracks
your weak topics and schedules reviews (SM-2). Works for any subject; every user has their own notes library.

Everything is free: open-source models running locally, plus the free tiers of Groq and Z.ai (no credit card).

> **Status: all 7 phases are done.** Run the web app with `streamlit run app.py`. Bulk-index big folders on a
> free Colab GPU with [notebooks/colab_index.ipynb](notebooks/colab_index.ipynb), and measure retrieval with
> `scripts\eval_retrieval.py`.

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
question ──► embed question ────┘──► top-k matching pages ──► Tutor (Groq vision LLM)
                                                              explains using ONLY those pages,
                                                              cites "(see Page 5 of notes.pdf)"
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
Indexing and retrieval need no key. The Tutor and quizzes need at least one of the two free keys below.
pixeltutor uses **Groq first and GLM as the fallback**. If Groq fails (error, rate limit, or no key), GLM answers automatically. One key is enough; with both you hit fewer rate-limit pauses.

### Getting a free Groq API key (primary)
1. Go to <https://console.groq.com> and sign up (Google or GitHub login works). No credit card is needed.
2. In the left menu open **API Keys**, click **Create API Key**, give it any name, and copy it. It is shown only once.
3. Paste it into `.env` as `GROQ_API_KEY=...` (no quotes, no spaces).
4. Check it: `python scripts\check_llm.py`. If it says the model is not available, pick a current vision model from <https://console.groq.com/docs/vision> and set `GROQ_MODEL`.

### Getting a free GLM API key (fallback, optional)
1. Go to <https://z.ai> and sign up.
2. Open **API Keys**, create a key, and copy it.
3. Paste it into `.env` as `GLM_API_KEY=...`. The default model `glm-4.6v-flash` is free. It is often busy ("overloaded"), which is why it's the fallback.

Never commit `.env`; it is already in `.gitignore`.
Check both backends with `python scripts\check_llm.py`.

---

## Run the web app

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. In the sidebar, type your name. **Every name has its own notes library** and its own progress: what Ali uploads is never searched for Sara. Under **Search in**, keep *All my notes* or pick one uploaded file to ask or quiz on just that file.

pixeltutor works for any subject (biology, math, languages, handwritten notes, diagrams). It only answers from the pages *you* uploaded and says so when the answer isn't in them.

| Tab | What you do |
|---|---|
| 📤 **Upload** | Drop photos (JPG/PNG) or PDFs, optionally add a subject and chapter, click **Index pages**. Pages already in your library are skipped. Below, **Your notes** lists your files; 🗑️ removes one (your quiz history stays). |
| 💬 **Ask** | Chat. The answer streams in, followed by thumbnails of the pages used (📌 = cited). Click a thumbnail to enlarge it. Typing "quiz me on vectors" here prepares a quiz in the Quiz tab. |
| 📝 **Quiz** | Pick **a file**, a topic, **my weak topics**, **due reviews** or a chapter, then the number of questions. Answer each MCQ and click **Check** for instant feedback, the explanation and the source page. Results go to the Progress agent. |
| 🃏 **Flashcards** | Same choices. **Flip**, then **✅ Knew it** or **❌ Didn't**. Each answer updates the card's SM-2 schedule. |
| 📊 **Dashboard** | Your pages, questions answered, accuracy, reviews due today, and a **mastery-per-topic** bar chart with the 60% weak line, a table view, and the list of due reviews. |

> **Upgrading from an earlier version?** Pages indexed before per-user libraries have no owner and won't show up. Stop the app, then run `python scripts\migrate_owner.py --user student` once (use your own name). `python scripts\migrate_owner.py --list` shows who owns which file, and `--move physics_ch2.pdf --from student --to demo` moves a file to another user.
>
> The app and the CLI scripts can't run at the same time: embedded Qdrant lets only one process open `data/qdrant`. Stop `streamlit` before running `index_folder.py` or `query.py`, or index through the Upload tab.

**Free-tier note:** a Groq rate-limit pause shows as a spinner. The app waits Groq's `retry-after` (sometimes up to a minute) instead of failing. Quizzes are cached, so reopening the same chapter costs nothing.

## Quick start (command line)

```powershell
.\.venv\Scripts\Activate.ps1

# 1. Run the tests
pytest -q

# 2. Get sample data: 15 pages of OpenStax College Physics, Ch. 2 (CC BY 4.0)
python scripts\download_samples.py
#    options: --chapter 3   --max-pages 20

# 3. Index the sample pages into the 'demo' user's library (first run downloads the model, ~500 MB)
python scripts\index_folder.py data\samples --user demo --subject Physics --chapter "2 Kinematics"

# 4. Ask a question; prints the best-matching pages of that user with scores
python scripts\query.py "what is displacement" --user demo
python scripts\query.py "what is acceleration" --user demo --top-k 5 --file physics_ch2.pdf

# 5. Get a step-by-step answer from the Tutor (needs a GLM or Groq key)
python scripts\check_llm.py
python scripts\query.py "difference between distance and displacement" --user demo --answer
python scripts\query.py "what is photosynthesis" --user demo --answer     # not in the notes -> says so
python scripts\query.py "explain velocity" --user demo --answer --weak "displacement,vectors"   # weak-topic boost

# 6. Take a quiz in the terminal (answers are saved to data\progress.db)
python scripts\quiz.py --user demo --topic "acceleration"         # 5 MCQs, answer with A-D
python scripts\quiz.py --user demo --chapter "2 Kinematics" --n 3
python scripts\quiz.py --user demo --topic "scalars and vectors" --type flashcard
python scripts\quiz.py --user demo --topic "velocity" --show      # print questions + answers
python scripts\quiz.py --user demo --topic "velocity" --fresh     # ignore cache, make a new quiz

# 7. Track progress
python scripts\progress.py --user demo        # mastery per topic, weak topics, reviews due
python scripts\quiz.py --user demo --weak     # new quiz on your weakest topics
python scripts\quiz.py --user demo --revise   # re-ask questions due today (no LLM call)

# 8. Chat: one box for everything (the router picks the right agents)
python scripts\chat.py --user demo                     # add --file notes.pdf to use one file only
#   You: explain the difference between speed and velocity
#   You: give me 3 mcqs about acceleration
#   You: make flashcards on vectors
#   You: revise
#   You: how am I doing?
python scripts\chat.py -m "explain displacement"      # one message, then exit
```

### Indexing your own notes
Put your photos (`.jpg`, `.png`, `.webp`, `.bmp`) or PDFs in a folder, then run:

```powershell
python scripts\index_folder.py data\mynotes --user ali --subject Biology --chapter "Cells"
```

Running the same command again is safe. Pages already in that user's library are skipped. `--user` defaults to `student`, the app's default name.

---

## Bulk indexing on a free Colab GPU

On a laptop CPU each page takes ~6.5 s to embed (a 300-page book ≈ 35 min). On Colab's free T4 GPU it is
well under a second per page. The notebook builds the index there and you merge it into your laptop.

1. **Pack the code** (no data, no `.env`, so your keys stay on your laptop):
   ```powershell
   python scripts\pack_code.py          # -> pixeltutor_code.zip
   ```
2. Open <https://colab.research.google.com> → **File → Upload notebook** → pick `notebooks\colab_index.ipynb`.
3. **Runtime → Change runtime type → T4 GPU**.
4. Run the cells top to bottom. They:
   - upload `pixeltutor_code.zip` (or clone your GitHub repo)
   - install the pinned packages (keeping Colab's CUDA PyTorch)
   - ask for your name (`USER`, the same name you use in the app) and your notes (upload, or a Google Drive folder)
   - index them, run a quick search, and download `pixeltutor_index.zip`
5. Back on the laptop, **stop the app**, then merge:
   ```powershell
   python scripts\import_index.py "$HOME\Downloads\pixeltutor_index.zip"
   streamlit run app.py
   ```
   The import only **adds** pages (nothing local is overwritten; importing twice is harmless) and copies the
   page images into `data\uploads`.

The notebook uses **ColSmol** by default, the same model the laptop uses, so the index works as-is.
ColQwen2 (`vidore/colqwen2-v1.0`) retrieves better but then the laptop must use it too
(`EMBED_MODEL=vidore/colqwen2-v1.0` in `.env`; slower, ~8 GB RAM). `import_index.py` tells you if this is needed.

`export_index.py` and `import_index.py` also work laptop-to-laptop, e.g. as a backup.

---

## Measuring retrieval (Recall@1 / Recall@3)

`data\eval\questions.csv` holds questions plus the page that answers each:

```csv
question,expected_page_id
What are the SI units of acceleration?,physics_ch2.pdf:12
Why is the average velocity zero for a round trip?,physics_ch2.pdf:10|physics_ch2.pdf:11
```

`expected_page_id` is a page id, or `file:page number`; separate several acceptable pages with `|`.

```powershell
python scripts\eval_retrieval.py --user demo                 # the 14 sample questions (physics sample)
python scripts\eval_retrieval.py --user ali --csv data\eval\my_questions.csv -v
python scripts\eval_retrieval.py --user ali --list-pages     # page ids, to write your own CSV
```

Result on the physics sample (15 pages, ColSmol-256M at 1024 px, CPU):

```
Recall@1: 86%   Recall@3: 93%   (14 questions, 0.16s per query)
```

The one miss asks which directions are "usually positive" (page 7), and the jet example on page 6 that
also talks about choosing a positive direction ranked first. Write a CSV for your own notes to see how well
retrieval works on your handwriting.

Example output of `query.py ... --answer`:
```
Top 3 page(s) for: 'what is the difference between distance and displacement'
  1. score= 14.340  Page 5 of physics_ch2.pdf      id=80141d1b4b7dc996
  2. score= 13.613  Page 6 of physics_ch2.pdf      id=277667ac26aaa15f
  3. score= 13.435  Page 8 of physics_ch2.pdf      id=215b744217f39abe

--- Tutor ---
1. Displacement is a vector quantity.
   * It is defined by both direction and magnitude. (see Page 6 of physics_ch2.pdf)
   ...
found in notes: True   cited page ids: ['277667ac26aaa15f', '80141d1b4b7dc996']
```

### How quizzes are made
- The Retriever finds the pages for your topic or chapter, and the model writes questions **only** from those page images.
- Output is JSON, validated with Pydantic:
  - MCQ: `{question, options[4], correct_index, explanation, topic, source_page_id}`
  - Flashcard: `{front, back, topic, source_page_id}`
- The model refers to pages as `P1`, `P2`, and the code maps these to real page IDs (models are bad at copying hashes).
- Invalid items (3 options, duplicate options, bad page reference, broken JSON) trigger **one** repair retry. The retry sends only the broken JSON and the errors, not the images, so it costs very few tokens.
- MCQ options are shuffled in code, because models tend to put the correct answer first.
- Quizzes are **cached** in `data/cache/quizzes/`. Same pages + same type + same count means no new LLM call. Use `--fresh` to force a new quiz.
- Up to 5 questions are made in one call. Larger quizzes are split into batches that don't repeat earlier questions.

### How the agents work together (LangGraph)

```mermaid
flowchart LR
    U[message] --> R{router}
    R -- explain --> W1[Progress: weak topics] --> RT1[Retriever] --> T[Tutor]
    R -- quiz --> W2[Progress: weak topics] --> RT2[Retriever] --> Q[Quiz]
    R -- revise --> D[Progress: due reviews]
    D -- cards due --> X[re-ask stored cards, no LLM]
    D -- nothing due --> W2
    R -- progress --> P[Progress report]
```

- **Router:** keyword rules first ("explain", "quiz me", "flashcards", "revise", "how am I doing"…). It only asks the LLM when no rule matches, which saves free-tier requests. It also pulls out the quiz topic, size and type: "give me 3 mcqs about acceleration" gives topic=acceleration, n=3, type=mcq.
- **Weak topics feed the other agents:** the Retriever adds a second search on them when explaining, and the Quiz agent focuses on them when you say "quiz me" without a topic.
- Agents load only when needed: "how am I doing?" answers in about 0.05 s without loading the embedding model or calling the LLM.
- A failing step (no pages indexed, LLM down) ends with a clear message instead of a crash.
- The Tutor's answer streams token by token through LangGraph's custom stream mode.

### How progress is tracked
- Every answer is saved in SQLite (`data/progress.db`) as an **Attempt**: user, question, topic, correct or not, and time.
- **Mastery (0–1) per topic** is the share of correct answers, with recent answers counting more (weight halves every 7 days).
  It starts at 0.5, so one lucky or unlucky answer can't swing it to 0 or 1: one right answer ≈ 0.67, one wrong ≈ 0.33.
- **Weak topics** are practiced topics with mastery below 0.6, weakest first. They feed back into the Retriever (`--weak` boost) and the Quiz agent (`quiz.py --weak`).
- **SM-2 spaced repetition:** every question gets a review card. Right answers push the next review out (1 day, 6 days, then longer). A wrong answer brings it back tomorrow.
  Cards store the full question, so `--revise` re-asks them **without any LLM call**.
- Quiz topics are kept **broad** (e.g. "acceleration"), and known topics are passed back to the model so the same names are reused. This makes mastery add up across quizzes.

### How the Tutor stays grounded
- Only the top `LLM_MAX_IMAGES` pages are sent to the model, and it is told to answer **only** from them.
- If the answer isn't on those pages, it replies "I couldn't find the answer to this in your uploaded pages."
- The model cites pages as `[P1]`, `[P2]`. These are rewritten to "(see Page N of file)" while streaming and returned as `cited_page_ids`.
- The answer streams token by token.

---

## Configuration

All settings live in `.env` and are read by [config.py](config.py).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BACKEND` | `groq` | Tried first: `groq`, `glm` or `ollama` |
| `LLM_FALLBACK` | `glm` | Used if the primary errors or has no key. Empty = no fallback. |
| `GLM_API_KEY` | – | Free key from z.ai |
| `GLM_MODEL` | `glm-4.6v-flash` | Z.ai vision model (free tier) |
| `GLM_BASE_URL` | `https://api.z.ai/api/paas/v4` | Z.ai OpenAI-compatible endpoint |
| `GROQ_API_KEY` | – | Free key from console.groq.com |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq vision model. `llama-4-scout` was shut down on 2026-07-17. |
| `GROQ_MAX_OUTPUT_TOKENS` | `1000` | Cap on reply length (Groq free tier rejects requests above 1000) |
| `OLLAMA_MODEL` | `qwen2.5vl:7b` | Used only when a backend is set to `ollama` |
| `LLM_MAX_IMAGES` | `3` | Images per LLM request (the Groq model's limit is 3; with a fallback, the stricter limit applies) |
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
| Groq answer with 3 page images | ~2–5 s (plus any rate-limit wait) |

Timings are logged on every run (`... took 0.22s`) so you can measure your own machine.

### Free-tier limits

**GLM (`glm-4.6v-flash`):** free. Z.ai's free tier is reported to allow about 1 request per second, but Z.ai has changed its free limits several times, so check <https://docs.z.ai>.

**Groq:**
For `qwen/qwen3.8-27b` the free tier allows **8,000 tokens/minute**, **1,000 output tokens/minute** and 1,000 requests/day.
A request asking for more than 1,000 output tokens is rejected outright, so pixeltutor caps Groq replies at `GROQ_MAX_OUTPUT_TOKENS=1000`.
Each page image costs about 1,800 tokens, so a 3-page question uses about 6,000 tokens: roughly **one question per minute**.
If you go faster, Groq returns HTTP 429 and pixeltutor waits automatically (exponential backoff that honors Groq's `retry-after`), so you'll just see a short pause.
With a fallback configured, the other backend is tried first. If both are busy, pixeltutor waits and retries up to 3 rounds instead of failing.
To get more questions per minute, set `LLM_MAX_IMAGES=2` (fewer pages per answer).
To avoid limits entirely, run a local model: install [Ollama](https://ollama.com), run `ollama pull qwen2.5vl:7b`, and set `LLM_BACKEND=ollama` (slow on CPU).

> **Note:** an index built with one model can only be searched with that same model.
> The Colab notebook uses ColSmol for that reason. If you index with ColQwen2 instead, set
> `EMBED_MODEL=vidore/colqwen2-v1.0` locally too.

---

## Project structure

```
pixeltutor/
  app.py                    Streamlit entry (streamlit run app.py)
  config.py                 settings from .env
  requirements.txt          pinned dependencies
  .env.example              template for .env
  scripts/
    download_samples.py     fetch one OpenStax chapter for testing
    index_folder.py         index a folder of images/PDFs
    query.py                test retrieval (+ --answer for the Tutor) from the CLI
    check_llm.py            test each LLM backend (GLM, Groq) separately
    quiz.py                 generate + take a quiz in the terminal (--weak, --revise)
    progress.py             show mastery per topic, weak topics, reviews due
    chat.py                 chat in the terminal through the LangGraph workflow
    migrate_owner.py        give old (owner-less) pages to a user; move a file between users
    pack_code.py            zip the code for the Colab notebook
    export_index.py         zip the index + page images
    import_index.py         merge an exported index into data\ (adds, never overwrites)
    eval_retrieval.py       Recall@1 / Recall@3 on data\eval\questions.csv
  notebooks/
    colab_index.ipynb       bulk indexing on a free Colab T4 GPU
  src/
    ingest/loader.py        PDF/photo -> normalized page images + metadata (incl. owner)
    ingest/indexer.py       Qdrant collection, per-user libraries, skip duplicates, search, delete a file
    ingest/transfer.py      export/import an index as a zip (rewrites image paths)
    utils/eval_metrics.py   hit matching, first-hit rank, Recall@k
    embeddings/colpali.py   model loading, embed_images(), embed_query()
    llm/base.py             VisionLLM interface: generate() / stream()
    llm/groq_llm.py         Groq backend (base64 JPEG, JSON mode, 429 backoff)
    llm/glm_llm.py          Z.ai GLM backend (fallback; prompt-based JSON, thinking off)
    llm/ollama_llm.py       optional local Ollama backend
    llm/fallback.py         primary -> fallback switching (Groq -> GLM)
    llm/retry.py            shared exponential backoff
    agents/retriever.py     query + filters + weak-topic boost -> pages (dedupe, max 5)
    agents/tutor.py         grounded step-by-step answers with page citations
    agents/quiz.py          MCQ/flashcard generation, Pydantic validation, repair retry
    utils/quiz_cache.py     JSON-file cache of generated quizzes
    agents/progress.py      record_attempt(), get_weak_topics(), get_due_reviews(), report()
    db/models.py            SQLite tables: Attempt, ReviewCard
    utils/spaced_repetition.py  SM-2 + recency-weighted mastery
    graph/state.py          LangGraph state (user_id, user_input, intent, filters, pages, answer, quiz, weak_topics…)
    graph/router.py         keyword rules + LLM fallback intent router
    graph/workflow.py       nodes, edges, lazy agent loading
    ui/common.py            cached agents (st.cache_resource), sidebar, page thumbnails + enlarge dialog
    ui/upload.py, ask.py, quiz_tab.py, flashcards.py, dashboard.py   one file per tab
    utils/images.py         resize, base64, hashing
    utils/timing.py         timing logs
    services.py             shared factories for the embedder and index
  tests/                    pytest tests
  data/eval/questions.csv   sample retrieval questions (committed)
  data/                     uploads, samples, qdrant DB, progress.db, quiz cache (gitignored)
```

---

## Roadmap

- [x] **Phase 1:** config, loader, embeddings, indexer, `index_folder.py`, `query.py`
- [x] **Phase 2:** VisionLLM interface (Groq + optional Ollama), Retriever and Tutor agents, `query.py --answer`
- [x] **Phase 3:** Quiz agent (MCQ and flashcards) with Pydantic-validated JSON
- [x] **Phase 4:** SQLite progress tracking, mastery per topic, SM-2 spaced repetition
- [x] **Phase 5:** LangGraph workflow (router → explain / quiz / revise / progress)
- [x] **Phase 6:** Streamlit app with Upload, Ask, Quiz, Flashcards and Dashboard tabs
- [x] **Phase 7:** Colab GPU indexing notebook, index export/import, `eval_retrieval.py` (Recall@1/@3), final docs
- [x] **Extra:** per-user libraries, "Search in" one file, delete a file from your library

---

## Troubleshooting

- **`Activate.ps1 cannot be loaded`:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- **`'<name>' has no pages yet`:** index with the same `--user` you query with, and make sure `EMBED_MODEL` is the model you indexed with. Pages from before per-user libraries: `python scripts\migrate_owner.py --user <name>`.
- **My answers use the wrong notes:** pick your file under **Search in** in the sidebar (or `--file` on the CLI).
- **Indexing is slow:** keep `EMBED_LONGEST_EDGE=-1` on CPU, or [bulk-index on Colab](#bulk-indexing-on-a-free-colab-gpu).
- **Imported pages don't show up:** use the same name in the sidebar as `USER` in the notebook, and check the `EMBED_MODEL` note printed by `import_index.py`.
- **`GROQ_MODEL ... is not available`:** Groq retires models. Run `python scripts\check_llm.py` to see the models on your key, and pick a current vision model from <https://console.groq.com/docs/vision>.
- **`Groq RateLimitError, retrying in 26s`:** normal on the free tier (see [limits](#free-tier-limits)). Just wait.
- **Qdrant "already accessed by another instance":** embedded Qdrant allows only one process at a time. Stop `streamlit` (Ctrl+C) before running CLI scripts, or the other way round.
- **First question in the app is slow:** the embedding model loads once per app start (~6 s, about a minute the very first time while it downloads).

## Credits

- Sample pages: *OpenStax College Physics*, CC BY 4.0, <https://openstax.org/details/books/college-physics>
- Models: [ColPali / colpali-engine](https://github.com/illuin-tech/colpali) (vidore)
