# OmniLake-GraphRAG

**A local RAG assistant that answers questions about SEC 10-K annual reports and cites the page each fact comes from.**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-black)
![Status](https://img.shields.io/badge/status-in%20progress-orange)

Everything runs on a laptop: no paid API, and no document leaves the machine.

```
$ python -m src.reasoning.generator "Which companies supply memory to NVIDIA?"

Answer:
SK Hynix Inc., Micron Technology, Inc., and Samsung. [1]

Sources:
  [1] NVIDIA 10-K, page 8
```

---

## Why this project

Annual reports are long (93 and 148 pages here), full of tables, and written in the first person ("*we* rely on TSMC…"). A basic search often returns the right topic but not the passage that answers the question. This project builds a retrieval pipeline step by step and **measures** each change, rather than assuming it helps.

The long-term goal is GraphRAG: adding a knowledge graph to answer questions that span several documents, such as *"Which manufacturer do NVIDIA and AMD both depend on?"*

## How it works

```
 PDF reports (NVIDIA, AMD 10-K)
        │
        ▼
 1. Extract text page by page ............ pdfplumber
        │
        ▼
 2. Split into chunks .................... sentence-aware, ≤150 words,
        │                                  + header "AMD 10-K annual report, page 17:"
        ▼
 3. Embed each chunk ..................... nomic-embed-text (768 dimensions, Ollama)
        │
        ▼
 4. Retrieve the top 5 chunks ............ Qdrant vector database (cosine similarity)
        │                                  (BM25, hybrid RRF and a reranker also implemented)
        ▼
 5. Generate a cited answer .............. llama3.2:3b (Ollama), temperature 0,
                                           "answer only from the sources, cite [n],
                                           otherwise say I don't know"
```

## Results

Retrieval is evaluated on **14 hand-written questions**, each with a piece of evidence that the retrieved chunk must contain (for example `"Taiwan Semiconductor"`).

- **Hit@5**: share of questions where a correct chunk is in the top 5.
- **MRR**: mean of 1/rank of the first correct chunk (1.0 = always first).

| Method | Hit@5 (v1 chunks) | Hit@5 (v2 chunks) | MRR (v1) | MRR (v2) |
|---|---|---|---|---|
| **Dense (embeddings)** | 0.64 | **1.00** | 0.46 | **0.82** |
| **Dense in Qdrant** | – | **1.00** | – | **0.82** |
| BM25 (keywords) | 0.79 | 0.57 | 0.58 | 0.40 |
| Hybrid (RRF) | 0.79 | 0.93 | 0.55 | 0.69 |
| Hybrid + cross-encoder reranker | 0.79 | 0.93 | 0.63 | 0.77 |

**v1 → v2 chunking:** cutting between sentences instead of every 200 words, and prefixing each chunk with its company and page. The second change mattered most: the reports say "we" and "our", so a chunk on its own often never names the company.

**What I learned from the evaluation:**
- My first evaluation counted a hit when the chunk came from the right *page*. That reported Hybrid Hit@5 = 0.93 while the chunk returned for *"Who manufactures AMD's chips?"* did not mention TSMC at all. Requiring evidence in the chunk dropped it to 0.79 and exposed the real problem: the chunks themselves.
- The company header helps dense search a lot but hurts BM25, because the same words get added to every chunk of a company.

**Limitations:** 14 questions is a small test set (one question = 0.07 Hit@5), and I wrote the questions while reading the reports, so they may favour dense search. A larger, independent test set is planned before drawing firm conclusions.

Raw outputs: [evaluation/results/](evaluation/results/).

## Project structure

```
src/
├── ai_extraction/
│   ├── pdf_parser.py     # PDF -> one record per page (company, file, page, text)
│   ├── chunker.py        # pages -> sentence-aware chunks with a context header
│   └── embedder.py       # chunks -> 768-dim embeddings with nomic-embed-text
├── reasoning/
│   ├── simple_search.py  # dense retrieval (cosine similarity, numpy)
│   ├── hybrid_search.py  # BM25 written from scratch + Reciprocal Rank Fusion
│   ├── reranker.py       # cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
│   └── generator.py      # full RAG: retrieve from Qdrant, then answer with citations
└── storage/
    └── qdrant_store.py   # load chunks into Qdrant and search them
docker-compose.yml        # Qdrant service
evaluation/
├── test_questions.json   # 14 questions with expected evidence
├── retrieval_eval.py     # Hit@5 and MRR for every retrieval method
└── results/              # saved evaluation outputs
```

## Run it

**Requirements:** Python 3.12, [Ollama](https://ollama.com/download), [Docker Desktop](https://www.docker.com/products/docker-desktop/), about 3 GB of disk space for the models.

```bash
git clone https://github.com/KhawlaHawari/OmniLake_GraphRag.git
cd OmniLake_GraphRag

python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate           # Linux / macOS

pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

**Get the data.** The reports are not stored in this repo. Download the latest Form 10-K PDFs from the [NVIDIA](https://investor.nvidia.com) and [AMD](https://ir.amd.com) investor relations sites (or from [SEC EDGAR](https://www.sec.gov/edgar/search/)) and save them as:

```
data/raw/nvidia_10k.pdf
data/raw/amd_10k.pdf
```

The results above use NVIDIA's 10-K for fiscal year 2026 and AMD's 10-K for fiscal year 2025.

**Build the index and ask a question:**

```bash
python -m src.ai_extraction.pdf_parser    # ~1 min
python -m src.ai_extraction.chunker
python -m src.ai_extraction.embedder      # ~10 min on CPU

docker compose up -d                      # start Qdrant (dashboard: http://localhost:6333/dashboard)
python -m src.storage.qdrant_store        # load the chunks into Qdrant

python -m src.reasoning.generator "Who manufactures AMD's chips?"
python -m evaluation.retrieval_eval       # reproduce the results table
```

On a CPU-only laptop, one answer takes about 1 to 3 minutes.

## Roadmap

- [x] PDF extraction with page-level metadata
- [x] Sentence-aware chunking with contextual headers
- [x] Local embeddings and dense retrieval
- [x] BM25, hybrid fusion (RRF) and cross-encoder reranking
- [x] Retrieval evaluation (Hit@5, MRR) with evidence-based matching
- [x] Answer generation with citations and refusal when the answer is missing
- [x] Qdrant vector database (Docker), same retrieval scores as the in-memory baseline
- [ ] Neo4j knowledge graph and graph + vector retrieval
- [ ] Agents: Text-to-Cypher and grounded self-critique
- [ ] Answer faithfulness evaluation
- [ ] Redis semantic cache, with latency measured before and after
- [ ] Lakehouse storage: MinIO + DuckDB
- [ ] FastAPI backend and web interface
- [ ] CI/CD (GitHub Actions), monitoring (Prometheus + Grafana), Kubernetes

## Acknowledgements

The architecture is inspired by [OmniLake-GraphRAG](https://github.com/ayebkalil/OmniLake-GraphRAG) by Khalil Ayeb. This repository is an independent implementation written from scratch as a learning project; it contains no code from the original.

The 10-K reports are public filings of NVIDIA Corporation and Advanced Micro Devices, Inc., available from the U.S. SEC.
