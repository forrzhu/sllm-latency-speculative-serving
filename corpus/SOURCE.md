# Corpus for Gate A–D prompts

Downloaded 2026-12-08 from the Hugging Face datasets-server rows API. Public dataset, not gated.

| Field | Value |
|---|---|
| Dataset | `ccdv/arxiv-summarization`, config `document`, split `validation` |
| Dataset revision (HF API `sha`, read 2026-12-08) | `240aaf1a969b3f8cd0ade6986bfad0cd730ee288` |
| Field used | `article` (abstracts not used), stripped of leading/trailing whitespace, joined with a blank line |
| `arxiv_validation_a.txt` | rows 0–99, 3,263,845 bytes, sha256 `b274a841ef936ee6abefac3a31349ab680e91b1e8816d145425396eefccfd4f8` |
| `arxiv_validation_b.txt` | rows 100–199, 3,419,849 bytes, sha256 `b24dc6c289ba90704b8e6367e50d07a383a358205e077839f7ca19077ec3847d` |

The rows API reads the dataset's converted parquet files; whether those match the revision above byte for byte was not checked. The sha256 values above freeze what was actually used.

Use: `CORPUS_A=corpus/arxiv_validation_a.txt`, `CORPUS_B=corpus/arxiv_validation_b.txt` in `gates/RUNBOOK.md` Gate A step 9. Roughly 1.6M tokens in total, far more than 3 classes × 10 prompts need.

Limits: the dataset replaces LaTeX math with `@xmath` placeholders, so this is real scientific prose but not clean text. It is real text for qualification (speculative acceptance on real language), not a representative coding or document-service workload. The proposal's main workloads (ShareGPT, APPS) were not prepared.
