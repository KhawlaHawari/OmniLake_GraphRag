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

## Knowledge graph (Neo4j)

Vector search cannot answer *"Which manufacturer do NVIDIA and AMD both depend on?"*: no single chunk says it. A knowledge graph can, by connecting facts from both reports.

```
(NVIDIA) ──MANUFACTURED_BY──► (TSMC) ◄──MANUFACTURED_BY── (AMD)
          source: NVIDIA p.8             source: AMD p.17, 36, 39
```

**How it is built:**
1. **Select chunks** that mention a relationship and name another company (54 of 1,089), to keep extraction time reasonable on a CPU.
2. **Extract triples** `(subject, relation, object)` with llama3.2:3b, JSON output, and a closed list of 6 relation types (`MANUFACTURED_BY`, `SUPPLIED_BY`, `COMPETES_WITH`, `ACQUIRED`, `PARTNERS_WITH`, `HAS_CUSTOMER`).
3. **Resolve entities**, so "Taiwan Semiconductor Manufacturing Company Limited (TSMC)" and "TSMC" become one node, and "we" becomes the reporting company.
4. **Filter**: the object must appear in the chunk, and the subject must be the reporting company (a 10-K describes its own relationships).
5. **Verify** each relation with a sentence-level keyword check, then load it into Neo4j with `MERGE`. Each relationship keeps its source page and chunk.

**Result:** 166 extracted relations → 82 verified, between 39 companies. The multi-hop query returns **TSMC**, with source pages from both reports.

**Verification trade-off**, measured on 16 hand-labelled relations ([details](evaluation/results/graph_verification.md)):

| Verification | True kept | False removed | Kept (of 166) |
|---|---|---|---|
| None | 8/8 | 0/8 | 166 |
| LLM yes/no (llama3.2:3b) | 4/8 | 8/8 | 27 |
| **Sentence keywords (used)** | **7/8** | 5/8 | 82 |

The LLM check is precise but drops half of the true facts (including NVIDIA → TSMC), so I chose the keyword check and accept some noise. A 3B model is the main limit here; a larger model is the planned next improvement.

## Project structure

```
src/
├── ai_extraction/
│   ├── pdf_parser.py     # PDF -> one record per page (company, file, page, text)
│   ├── chunker.py        # pages -> sentence-aware chunks with a context header
│   ├── embedder.py       # chunks -> 768-dim embeddings with nomic-embed-text
│   ├── triplet_extractor.py  # LLM extraction of company relationships + entity resolution
│   └── triplet_verifier.py   # verifies each relation (sentence keywords or LLM yes/no)
├── reasoning/
│   ├── simple_search.py  # dense retrieval (cosine similarity, numpy)
│   ├── hybrid_search.py  # BM25 written from scratch + Reciprocal Rank Fusion
│   ├── reranker.py       # cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
│   └── generator.py      # full RAG: retrieve from Qdrant, then answer with citations
└── storage/
    ├── qdrant_store.py   # load chunks into Qdrant and search them
    └── neo4j_store.py    # load relations into Neo4j, multi-hop Cypher queries
docker-compose.yml        # Qdrant and Neo4j services
.env.example              # Neo4j credentials template (copy to .env)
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

copy .env.example .env                    # then choose a Neo4j password in .env
docker compose up -d                      # start Qdrant (http://localhost:6333/dashboard) and Neo4j (http://localhost:7474)
python -m src.storage.qdrant_store        # load the chunks into Qdrant

python -m src.ai_extraction.triplet_extractor   # ~30 min on CPU: extract company relationships
python -m src.ai_extraction.triplet_verifier    # verify them
python -m src.storage.neo4j_store               # build the graph and run the multi-hop query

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
- [x] Neo4j knowledge graph: LLM relation extraction, entity resolution, verification, multi-hop queries
- [ ] Graph + vector retrieval combined in the answer pipeline (GraphRAG)
- [ ] Larger model for relation extraction (current 3B model is the main quality limit)
- [ ] Agents: Text-to-Cypher and grounded self-critique
- [ ] Answer faithfulness evaluation
- [ ] Redis semantic cache, with latency measured before and after
- [ ] Lakehouse storage: MinIO + DuckDB
- [ ] FastAPI backend and web interface
- [ ] CI/CD (GitHub Actions), monitoring (Prometheus + Grafana), Kubernetes

## Acknowledgements

The architecture is inspired by [OmniLake-GraphRAG](https://github.com/ayebkalil/OmniLake-GraphRAG) by Khalil Ayeb. This repository is an independent implementation written from scratch as a learning project; it contains no code from the original.

The 10-K reports are public filings of NVIDIA Corporation and Advanced Micro Devices, Inc., available from the U.S. SEC.
