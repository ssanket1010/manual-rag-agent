# Manual RAG Agent

Ask questions about technical PDF manuals through the browser UI or FastAPI. A LangChain agent searches a local Chroma index, cites PDF pages, and uses numeric tools when an answer requires a calculation. The included Mica bench robot is fictional, and its operator and service guides are bundled in [output/pdf](output/pdf).

```mermaid
flowchart LR
    PDF[Technical PDFs] --> SPLIT[Page extraction and chunking]
    SPLIT --> EMBED[NVIDIA hosted embeddings]
    EMBED --> CHROMA[(Chroma)]
    API[FastAPI POST /ask] --> AGENT[LangChain agent with NVIDIA hosted chat]
    AGENT --> SEARCH[search_manuals]
    SEARCH --> CHROMA
    AGENT --> CALC[calculate]
    AGENT --> CONVERT[convert_units]
    AGENT --> ANSWER[Answer, page citations, and tool trace]
```

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and get an API key from [NVIDIA Build](https://build.nvidia.com/models). In the repository root, enter the key at the hidden terminal prompt and start the app.

```bash
printf 'NVIDIA API key: '
read -rs NVIDIA_API_KEY
printf '\n'
export NVIDIA_API_KEY
uv sync --locked
uv run --locked uvicorn rag_agent.api:app
```

Open the [browser UI](http://127.0.0.1:8000/) and ask a question. The UI shows the answer, expandable excerpts from cited PDF pages, and the tools used. The same FastAPI process serves the page and the API.

To add a manual, choose **Upload a PDF**, select a text-based PDF up to 20 MiB, and click **Upload PDF**. The app indexes the new file immediately and keeps its searchable text and page references in Chroma across restarts. NVIDIA receives the extracted text to build embeddings. For image-only scans, run OCR before uploading.

The API builds the index at startup if needed. Run `uv run --locked python -m rag_agent.index` to index a corpus ahead of time. NVIDIA receives PDF passages during indexing, and receives questions and retrieved excerpts while answering. Chroma stores the index on your machine. The app needs internet access and consumes NVIDIA API quota. [Chat endpoint](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-5-lightning-30b-a3b-infer) · [Embedding endpoint](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-embed-1b-infer)

For direct API access, open [Swagger UI](http://127.0.0.1:8000/docs) or send a request.

```bash
curl -fsS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the minimum dock clearance in millimeters?"}'
```

The response includes the answer, an abstention flag, page citations such as `[mica-operator.pdf p.1]`, passages retrieved by the tools, and the names of tools that ran successfully. `GET /health` reports index readiness and the configured models. `POST /ask` reports an error if the NVIDIA call fails.

## Run in Docker

Export `NVIDIA_API_KEY` as shown above. The named volume stores the index across container runs. Open the [browser UI](http://127.0.0.1:8000/) after startup.

```bash
docker build -t manual-rag-agent .
docker run --rm -p 127.0.0.1:8000:8000 \
  -e NVIDIA_API_KEY \
  -v manual-rag-data:/app/.chroma \
  manual-rag-agent
```

The API has no authentication and the example publishes it on loopback.

## Bring your own manuals

Set `RAG_PDF_DIR` to a directory of text-based PDFs. In Docker, mount the directory with `-v /absolute/path/to/manuals:/manuals:ro -e RAG_PDF_DIR=/manuals`. OCR image-only PDFs first.

| Variable | Local default | Purpose |
| --- | --- | --- |
| `NVIDIA_API_KEY` | Required | Secret used for NVIDIA Build API requests |
| `RAG_PDF_DIR` | `output/pdf` | Recursively scanned source directory |
| `RAG_INDEX_DIR` | `.chroma` | Persistent Chroma data |
| `RAG_TOP_K` | `3` | Passages returned per search call, from 1 to 10 |
| `RAG_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Tool-capable NVIDIA hosted chat model |
| `RAG_EMBED_MODEL` | `nvidia/nemotron-3.5-embed-1b` | NVIDIA embedding model with passage and query modes |

The index tracks each passage's relative filename and 1-based PDF page number. It uses cosine similarity over hosted embeddings. Changes to PDF paths, content, or embedding model produce a fresh collection. Run one API worker per persistent Chroma directory. The agent checks that its citations match pages returned by the search tool. Citation verification alone cannot establish that a claim is supported by the page.

Each request starts with `search_manuals`. The agent can make follow-up searches, use `calculate` for decimal arithmetic, or call `convert_units` for length, time, and mass conversions. Implementation references include [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents), [LangChain's NVIDIA integration](https://github.com/langchain-ai/langchain-nvidia), and [Chroma queries](https://docs.trychroma.com/docs/collections/query-and-get).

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

### Recorded results

Both runs used the bundled manuals, top-k of 3 per search, and sequential requests from Apple Silicon. The NVIDIA run uses Nemotron 3.5 Lightning for chat and Nemotron 3.5 Embed 1B for embeddings.

| Metric | NVIDIA hosted | Qwen3 4B local baseline |
| --- | ---: | ---: |
| Retrieval hit rate | 100% (36/36) | 97.2% (35/36) |
| Answer accuracy | 95% (38/40) | 87.5% (35/40) |
| Median latency | 2.60 s | 2.95 s |
| p95 latency | 4.54 s | 6.09 s |
| Expected numeric tool used | 5/6 | 3/6 |

Both runs abstained on all four unsupported questions. The [NVIDIA report](evaluation/results.nvidia.json) and [local-model report](evaluation/results.json) include individual answers, retrieved pages, and tool traces.
