# Manual RAG Agent

Ask questions about technical PDF manuals through the browser UI or FastAPI. A LangChain agent searches a local Chroma index, cites PDF pages, and uses numeric tools when an answer requires a calculation. The included Mica bench robot is fictional, and its operator and service guides are bundled in [output/pdf](output/pdf).

```mermaid
flowchart LR
    PDF[Technical PDFs] --> SPLIT[Page extraction and chunking]
    SPLIT --> CHROMA[(Chroma)]
    API[FastAPI POST /ask] --> AGENT[LangChain agent with Ollama]
    AGENT --> SEARCH[search_manuals]
    SEARCH --> CHROMA
    AGENT --> CALC[calculate]
    AGENT --> CONVERT[convert_units]
    AGENT --> ANSWER[Answer, page citations, and tool trace]
```

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download). Start Ollama with `ollama serve` in a separate terminal if it is not already running. From the repository root, pull the model and start the app.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
uv sync --locked
uv run --locked uvicorn rag_agent.api:app
```

Open the [browser UI](http://127.0.0.1:8000/) and ask a question. The UI shows the answer, expandable excerpts from cited PDF pages, and the tools used. The same FastAPI process serves the page and the API.

The API builds the index at startup if needed. Run `uv run --locked python -m rag_agent.index` to index a corpus ahead of time. First-time setup needs internet access for the chat model and the [BGE Small English embedding model](https://huggingface.co/BAAI/bge-small-en-v1.5). No API keys are needed, and embedding and inference run locally after setup.

For direct API access, open [Swagger UI](http://127.0.0.1:8000/docs) or send a request.

```bash
curl -fsS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the minimum dock clearance in millimeters?"}'
```

The response includes the answer, an abstention flag, page citations such as `[mica-operator.pdf p.1]`, passages retrieved by the tools, and the names of tools that ran successfully. `GET /health` reports index readiness and the configured model. `POST /ask` reports a provider error if Ollama is unavailable.

## Run in Docker

With the Ollama model already pulled on the host, build and run the app. The named volume stores the index and embedding cache across container runs. Open the [browser UI](http://127.0.0.1:8000/) after startup.

```bash
docker build -t manual-rag-agent .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v manual-rag-data:/app/.chroma \
  manual-rag-agent
```

The image defaults to `http://host.docker.internal:11434` for Docker Desktop. On native Linux Docker, add `--add-host=host.docker.internal:host-gateway` and make Ollama reachable from the Docker bridge. If Ollama runs on another container or host, set `RAG_OLLAMA_URL` to its reachable address. The API has no authentication and the example publishes it on loopback.

## Bring your own manuals

Set `RAG_PDF_DIR` to a directory of text-based PDFs. In Docker, mount the directory with `-v /absolute/path/to/manuals:/manuals:ro -e RAG_PDF_DIR=/manuals`. OCR image-only PDFs first.

| Variable | Local default | Purpose |
| --- | --- | --- |
| `RAG_PDF_DIR` | `output/pdf` | Recursively scanned source directory |
| `RAG_INDEX_DIR` | `.chroma` | Persistent Chroma data |
| `FASTEMBED_CACHE_PATH` | `<RAG_INDEX_DIR>/embedding-cache` | Local embedding model cache |
| `RAG_TOP_K` | `3` | Passages returned per search call, from 1 to 10 |
| `RAG_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` | Tool-capable Ollama model |
| `RAG_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL |

The index tracks each passage's relative filename and 1-based PDF page number. It uses cosine similarity over local embeddings. On startup, changes to PDF paths or content produce a fresh collection and leave older snapshots on disk. Run one API worker per persistent Chroma directory. The agent checks that its citations match pages returned by the search tool. Citation verification alone cannot establish that a claim is supported by the page.

Each request starts with `search_manuals`. The agent can make follow-up searches, use `calculate` for decimal arithmetic, or call `convert_units` for length, time, and mass conversions. Implementation references include [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents), [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama), and [Chroma queries](https://docs.trychroma.com/docs/collections/query-and-get).

## Evaluate

Start the API with the bundled manuals, then run the evaluation from the repository root.

```bash
uv run --locked python -m evaluation.run --output evaluation/results.local.json
```

The [40 labeled cases](evaluation/questions.jsonl) cover 30 manual lookups, 3 arithmetic questions, 3 unit conversions, and 4 questions with no answer in the corpus. The runner makes one warm-up request and then sends the cases sequentially over HTTP.

- **Retrieval hit rate** measures whether all labeled pages appeared in the passages the agent retrieved. Its denominator is the 36 questions with labeled evidence. Each search call contributes up to the configured top-k passages.
- **Answer accuracy** requires the expected terms or values and citation on answerable cases. For unsupported questions it requires abstention. The rule-based score is specific to this corpus and can miss valid paraphrases or accept a response that contains a correct phrase alongside an error.
- **Latency** reports median, p95, and mean end-to-end time for successful HTTP responses. The warm-up request is excluded.
- **Tool use** reports whether the expected tool completed successfully for each question. HTTP errors are recorded and count as evaluation misses.

### Recorded result

Qwen3 4B with the bundled manuals, top-k of 3 per search, and sequential requests on Apple Silicon.

| Metric | Result |
| --- | ---: |
| Retrieval hit rate | 97.2% (35/36) |
| Answer accuracy | 87.5% (35/40) |
| Median latency | 2.95 s |
| p95 latency | 6.09 s |
| Expected numeric tool used | 3/6 |

All four unsupported questions produced an abstention. The [recorded run](evaluation/results.json) contains the answers, retrieved pages, and tool traces for all 40 cases.
