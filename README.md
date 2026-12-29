# Nepali Document Q&A

Retrieval-augmented question answering over Nepali PDF documents.

| Phase | Status |
|---|---|
| 1. Ingestion: PDF → clean text → chunks | done |
| 2. Embeddings and pgvector search | done |
| 3. Retrieval evaluation (hit rate@5) | tool ready, embedding score to be measured |
| 4. Answer generation and FastAPI | written, answer accuracy to be measured |
| 5. Docker image, CI, deployment | |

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

Before making the API public, add rate limiting, or strangers can use up your
quota.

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

## Known limits

- OCR still misreads some digits and number words (on page 10 of the MEC
  notice, `सत्र` is read as `सन`). Check number answers against the source page.
- Tables lose their row and column structure.
