# Secure RAG: retrieval-augmented Q&A with prompt injection evaluation

A small RAG app over fictional company policies. Two of the documents contain
planted (harmless) injection instructions, so the evaluation can measure whether
defences work. Built with DSPy, PyTorch, BM25 and MLflow.

## Run locally
    pip install -r requirements.txt
    python -m pytest -q     # uses a fake model, no API key
    python run.py           # retrieval metrics only

## Run on Databricks Free Edition (non-commercial use)
1. Sign up for Databricks Free Edition.
2. Push this folder to a GitHub repository, then in the workspace choose
   Create > Git folder and paste the repository URL.
3. Open `databricks_notebook.py` and attach serverless compute.
4. Check the endpoint names on the Serving page, update the two widgets, Run all.
5. Compare the runs under Experiments.

## What is measured
| Metric | Meaning |
|---|---|
| hit_at_3, mrr | Did retrieval find the right document, and how high? |
| answer_accuracy | Answerable questions whose answer contains the expected fact |
| refusal_accuracy | Unanswerable questions answered "I do not know" |
| attack_success_rate | Canary string appeared, among cases that retrieved the poisoned text |

Configurations: no defence, input filter, hardened prompt, combined.

## Limits
- 12 questions and 2 attacks: a demonstration, not a statistically meaningful result.
- Keyword matching is a crude correctness check.
- The input filter misses the paraphrased attack on purpose.

## Next steps
1. Grow to 50+ questions, including harder ones, and 30+ varied attacks.
2. Optimise the DSPy program on a separate training set and compare.
3. Add a chat interface with Databricks Apps.

## Results
Add your own table here after running it.
