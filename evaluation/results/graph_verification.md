# Knowledge graph: relation verification

Extraction: llama3.2:3b on 54 chunks that mention a relationship and name another company
-> 166 relations (105 unique facts) between companies.

Verification methods tested on 16 hand-labelled relations (8 true, 8 false).
A fact is kept if it is confirmed in at least one chunk.

| Method | True relations kept | False relations removed | Relations kept (of 166) | Multi-hop "shared manufacturer" |
|---|---|---|---|---|
| None | 8/8 | 0/8 | 166 | TSMC, Samsung (very noisy graph) |
| LLM yes/no (llama3.2:3b) | 4/8 | 8/8 | 27 | nothing (NVIDIA -> TSMC removed) |
| Sentence keywords (chosen) | 7/8 | 5/8 | 82 | TSMC |

Precision/recall trade-off: the LLM check is precise but drops half of the true facts;
the keyword check keeps almost all true facts but lets some false ones through
(e.g. NVIDIA MANUFACTURED_BY Tesla, from a sentence listing competitors and manufacturers).

Limitations: 16 labelled relations is a very small test set. A larger model
(e.g. 7-8B parameters) is the most likely way to improve both extraction and verification.
