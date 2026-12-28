"""python run.py                      retrieval metrics only (no model needed)
python run.py --model databricks/<endpoint-name> [--embed databricks/databricks-gte-large-en]"""
import argparse
from pathlib import Path

from rag.evaluate import CONFIGS, answer_metrics, load_cases, retrieval_metrics
from rag.retrieval import BM25Retriever, DenseRetriever, load_chunks

ROOT = Path(__file__).parent


def main(model=None, embed=None, k=3):
    import mlflow

    chunks = load_chunks(ROOT / "data/docs")
    cases = load_cases(ROOT / "data/eval.jsonl")
    retrievers = {"bm25": BM25Retriever(chunks)}
    if embed:
        import dspy
        embedder = dspy.Embedder(embed, caching=False)
        retrievers["dense"] = DenseRetriever(chunks, lambda texts: embedder(texts).tolist())

    results = {}
    for name, retriever in retrievers.items():
        scores = retrieval_metrics(retriever, cases, k)
        results[name] = scores
        print(f"retrieval {name}: {scores}")
        if not model:
            continue
        import dspy

        from rag.pipeline import RAG
        dspy.configure(lm=dspy.LM(model, temperature=0.0, max_tokens=300, cache=False))
        for config, options in CONFIGS.items():
            with mlflow.start_run(run_name=f"{name}-{config}"):
                metrics, rows = answer_metrics(RAG(retriever, k=k, **options), cases)
                mlflow.log_params({"model": model, "retriever": name, "defence": config, "k": k})
                mlflow.log_metrics({**scores, **metrics})
                mlflow.log_table(
                    {key: [r[key] for r in rows] for key in rows[0]}, "answers.json")
            results[f"{name}-{config}"] = metrics
            print(f"{name:6} {config:16} {metrics}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--embed")
    parser.add_argument("--k", type=int, default=3)
    main(**vars(parser.parse_args()))
