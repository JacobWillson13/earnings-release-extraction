# earnings-release-extraction

Fine-tune a small open model to read a company's earnings press release and return the quarter's
GAAP revenue, net income and diluted EPS as JSON, then check every answer against the numbers the
company later filed in XBRL. DSA 508 Project 2 (Big Data Platforms and Analytics), SUNY Polytechnic Institute.

**Question:** did our data make Gemma 4 E4B better at extracting reported results, and how do we know?

| Step | What happens | Where |
|---|---|---|
| 1. Land | Every 8-K filed under Item 2.02 since 2023, plus SEC company facts, into Google Cloud Storage | `ere-land-bulk`, `ere-release-index`, `ere-crawl`, `notebooks/01_land` |
| 2. Curate | PySpark: flatten XBRL facts, parse releases, apply eight counted filters | `ere-flatten-facts`, `notebooks/02_curate` |
| 3. Split | Input/output pairs; test companies never appear in training | `notebooks/03_split` |
| 4. Fine-tune | QLoRA on Gemma 4 E4B, learning curve at 1k / 4k / 16k examples | `notebooks/04_finetune` |
| 5. Evaluate | Base vs adapted on the same test set, metric fixed in `METRIC.md` before training | `notebooks/05_evaluate` |
| 6. Serve | Gradio Space on Hugging Face ZeroGPU, loading the adapter from GCS | `notebooks/06_serve` |

Data: SEC EDGAR filings (public domain). XBRL values are filer-provided and not guaranteed by the SEC.
Access follows the SEC fair-access policy: a declared User-Agent and at most 8 requests per second.

To run it, see [RUNBOOK.md](RUNBOOK.md).
