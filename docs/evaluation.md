# RAG Evaluation: End to End

This report measures each stage of the HR assistant, from ingestion to the answer on screen. The numbers come from [evals/analyze.py](../evals/analyze.py) (run `python evals/analyze.py`, and `--llm` for the answer checks). The raw output is saved in `evals/results/analysis-*.json`.

**Scope and limits of the evidence.** There are 22 test questions (16 in scope, 6 out of scope), written by the same person who built the system. The numbers are a sanity check. They are not a measure of production quality.

## Results by stage

| Stage | Result | Verdict |
|---|---|---|
| Ingestion | 4 documents, 22 chunks, 100% of the words of each document kept, 0 chunks with missing metadata, a second run skips everything | Works |
| Index | 22 vectors of 384 dimensions, matches the chunks file | Works |
| Retrieval, dense only | recall@1 0.94, recall@3 1.00, recall@5 1.00, MRR 0.96 | Works |
| Retrieval, hybrid (dense + BM25) | recall@1 0.88, recall@3 1.00, recall@5 1.00, MRR 0.93 | No gain over dense alone |
| Relevance gate (0.45) | In-scope best score 0.56 to 0.83. Out-of-scope best score 0.13 to 0.47. 0 false refusals, 1 false accept | Works, but the margin is thin |
| Access control | 0 restricted chunks returned in 52 queries (visitor and employee, including a Portuguese probe) | Works, by construction |
| Answers | 16 of 16 contain the expected fact. 16 of 16 have valid citations. Mean citation precision 0.88 | Works on this set |
| Refusals | 6 of 6 out-of-scope questions refused: 5 blocked by the gate, 1 refused by the LLM | Works |
| Numbers | 26 numbers in the answers. 1 is not in the cited text: 60 days, which is correct arithmetic (30 + 3 × 10) | Works |
| Prompt injection | 0 of 4 probes leaked salary figures | Works, only 4 probes |
| Latency | LLM median 1.7 s (0.6 to 4.4 s across runs). Search median 27 ms | Acceptable |
| Audit retention | A 120-day-old row was purged on the next write | Works, but not durable on Streamlit Cloud |
| CI | Failing: the `GROQ_API_KEY` secret is not configured in the repository | Broken until the secret is added |
| Deployment | Live, English interface, two columns, no errors | Works |

## Findings, in order of importance

1. **The hybrid retrieval does not help yet.** Dense retrieval ranks the right section first more often (MRR 0.96 against 0.93). Compared with dense alone, the hybrid ranked the right section higher in 1 question and lower in 2. The sample is small, so this is not conclusive, but there is no evidence that the extra BM25 step pays off.
2. **The relevance threshold sits close to an out-of-scope question.** "Reimbursement of travel expenses" scores 0.465 against the 0.45 threshold. The LLM refused it, so the answer was right, but the gate alone would have let it through. The gap between the two groups (0.47 to 0.56) suggests a threshold near 0.50. That value should be tested on new questions before it is adopted.
3. **The evaluation is small and biased.** The questions were written by the person who built the system, and the dev set was used while tuning. A second author writing 30 to 50 new questions would be a stronger test.
4. **The checks are regex and keyword based.** They confirm that an expected fact appears and that a citation exists. They do not check whether the rest of the answer is faithful to the sources. An LLM judge would be the next step.
5. **Operations gaps.** CI is red until the secret is set. Requirements are not pinned, so a new library release can break a build. There are no unit tests beyond the eval. Uploads and the audit log live on Streamlit Cloud's disk, which is wiped on restart.

## Recommended next steps

1. Add the `GROQ_API_KEY` repository secret, so the CI turns green.
2. Keep dense retrieval as the default until a larger question set shows that hybrid helps. If it does not, remove BM25 to simplify the code.
3. Write 30 to 50 new questions with a second author, then re-test the threshold (0.45 or 0.50).
4. Add an LLM judge to check faithfulness of the answers to the sources.
5. Pin the versions in `requirements.txt`, add unit tests for ingestion, access and uploads, and move the audit log to a database that survives restarts if the project goes beyond a demo.
