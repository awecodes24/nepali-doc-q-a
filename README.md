# Nepali Document Q&A

Retrieval-augmented question answering over Nepali PDF documents.

| Phase | Status |
|---|---|
| 1. Ingestion: PDF → clean text → chunks | done |
| 2. Embeddings and pgvector search | done |
| 3. Retrieval evaluation (hit rate@5) | tool ready, embedding score to be measured |
| 4. Answer generation and FastAPI | written, answer accuracy to be measured |
| 5. Docker image, CI, deployment | image and CI written, hosting to be chosen |

## Setup (Windows PowerShell)

Needs Python 3.10+, Docker Desktop (running) and Tesseract, with
`nep.traineddata` and `eng.traineddata` in `tessdata/`.

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    curl.exe -L -o tessdata/Devanagari.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/script/Devanagari.traineddata
    docker compose up -d --wait

## Run

    python src/nepali_qa/ingestion.py   # data/raw -> data/processed
    python -m nepali_qa.index           # embed and store (first run downloads ~1.1 GB)
    python -m nepali_qa.search          # type questions, see retrieved chunks
    pytest -rs                          # tests; uses its own database

To try another model, set it and re-index:
`$env:EMBEDDING_MODEL = "BAAI/bge-m3"`

## Evaluate retrieval

    python src/nepali_qa/ingestion.py   # needed once, to apply the OCR settings
    python -m nepali_qa.index
    python -m nepali_qa.evaluate        # keyword search vs the embedding model

`eval/questions.jsonl` holds one question per line, with the file and page that
answer it and a short string the answer must contain. Check them against the
PDFs and add your own.

- **hit@k:** a chunk from the right page is in the top k.
- **MRR@5:** higher when the right page is ranked nearer the top.
- **answer@5:** a top-5 chunk from the right page contains the answer itself.
- **Answer missing from the extracted text:** an OCR error. No model can fix it.

To compare models, give them the same chunk size, then re-index and evaluate:

    $env:EMBEDDING_MODEL = "BAAI/bge-m3"
    python -m nepali_qa.index --max-tokens 256
    python -m nepali_qa.evaluate

If you use these questions to pick a model, write new ones before quoting a
final score.

## Ask questions

Answers come from a language model, by default Gemini's free tier. Create a key
in Google AI Studio (aistudio.google.com), then:

    pip install -e ".[dev]"             # once, for the new packages
    $env:LLM_API_KEY = "your-key"       # per PowerShell window; never commit it
    python -m nepali_qa.answer "मेडिकल प्रवेश परीक्षाको फाराम भर्ने अन्तिम मिति कहिले हो?"
    uvicorn nepali_qa.api:app           # try it at http://127.0.0.1:8000/docs
    python -m nepali_qa.evaluate_answers

The last command asks every question in `eval/questions.jsonl` plus four the
documents cannot answer (`eval/unanswerable.jsonl`). It pauses between
questions to stay within the free rate limit. Read `eval/answers.jsonl` before
quoting a score: the automatic check can mark a correct rewording as wrong.

Google may use free-tier prompts to improve its products. That is acceptable
for public notices, not for private documents.

Any OpenAI-compatible API works: set `LLM_BASE_URL`, `LLM_MODEL` and
`LLM_API_KEY`. (Hugging Face's hosted models now need paid credits.)

## Demo page

`uvicorn nepali_qa.api:app` serves a question page at http://127.0.0.1:8000 and
the API docs at `/docs`. Across all users it accepts 10 questions a minute, to
protect the free quota; change this with `RATE_LIMIT_PER_MINUTE`.

## Run everything in Docker

Run ingestion first, then:

    $env:LLM_API_KEY = "your-key"
    docker compose --profile app up -d --build --wait

This starts the database, indexes `data/processed/chunks.jsonl`, then starts the
app on port 8000. The first build downloads the embedding model (about 1.1 GB).

## CI

On each push to `main` and each pull request, `.github/workflows/ci.yml` lints,
runs the tests against PostgreSQL, builds the image, and smoke-tests it with the
real embedding model. Pushes to `main` also publish the image to
`ghcr.io/<owner>/<repository>`.

## Latency

With the app running:

    python eval/latency.py http://127.0.0.1:8000

It sends 40 questions slowly enough to stay under the rate limit, and prints
p50 and p95 for the whole request, retrieval and generation.

## Hosting

The host needs well over 512 MB of memory: the model weights alone are about
1.1 GB. It also needs a PostgreSQL with pgvector. Index it once from your
computer by setting `DATABASE_URL` and running `python -m nepali_qa.index`, then
give the app the same `DATABASE_URL` and `LLM_API_KEY` as secrets.

## Design decisions

- **OCR:** Tesseract `Devanagari+eng` at 300 DPI. On 30 facts read by eye from
  four scanned pages it got 29 right; `nep+eng` at 200 DPI got 22
  (`python eval/ocr_check.py`).
- **Token-limit splitting:** a model silently ignores text past its limit
  (512 tokens for e5), so longer chunks are split before embedding.
- **Prefixes:** e5 models expect `query: ` and `passage: `.
- **Search:** cosine distance with an HNSW index. At this size an exact scan
  would do; the index matters as the corpus grows.
- **Re-indexing:** one transaction, so a failed run keeps the old index.
- **Grounding:** the model may use only the retrieved passages, must cite
  them, and replies `NOT_FOUND` when they lack the answer.
- **API:** the model loads once, database connections are pooled and released
  before the slow model call, and error details stay in the server log.
- **Image:** CPU-only PyTorch, the model baked in, and no root user.

## Known limits

- OCR still misreads some digits and number words (on page 10 of the MEC
  notice, `सत्र` is read as `सन`). Check number answers against the source page.
- Tables lose their row and column structure.