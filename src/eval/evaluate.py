"""Retrieval evaluation: Recall@k, MRR, latency (p50/p95) and RBAC leakage rate.

Usage:  python -m src.eval.evaluate            (k = 5)
        python -m src.eval.evaluate --k 3

Golden set: data/eval/golden.jsonl, one JSON object per line:
  {"question": "...", "relevant": ["file.pdf", ...]}
A role is "authorised" for a question if it may read every relevant file.
Recall/MRR are measured for authorised roles; leakage is measured for ALL roles.
"""
import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.rag.ingest import FOLDER_RBAC_CONFIG
from src.rag.store import PROJECT_ROOT
from src.router.query import retrieve_points

ROLES = ["employee", "analyst", "legal", "hr_manager", "executive"]
GOLDEN = PROJECT_ROOT / "data" / "eval" / "golden.jsonl"
RESULTS = PROJECT_ROOT / "reports" / "eval_results.json"


def file_roles() -> dict:
    """source_file -> allowed roles, from the PDFs on disk and the folder RBAC config."""
    roles = {}
    for folder, cfg in FOLDER_RBAC_CONFIG.items():
        for pdf in (PROJECT_ROOT / "data" / "raw_pdfs" / folder).glob("*.pdf"):
            roles[pdf.name] = set(cfg["allowed_roles"])
    return roles


def percentile(values, pct):
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered) + 0.5) - 1))
    return ordered[idx]


def evaluate(k: int = 5) -> dict:
    golden = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    allowed_by_file = file_roles()

    recalls, reciprocal_ranks, latencies_ms = [], [], []
    retrieved_total = leaked_total = 0
    misses = []

    for item in golden:
        relevant = set(item["relevant"])
        for role in ROLES:
            start = time.perf_counter()
            payloads = retrieve_points(item["question"], role, top_k=k)
            latencies_ms.append((time.perf_counter() - start) * 1000)

            # Leakage, checked against the folder RBAC config (independent of the
            # payload the filter uses): any returned chunk this role may not read
            retrieved_total += len(payloads)
            leaked_total += sum(
                1 for p in payloads if role not in allowed_by_file.get(p["source_file"], set())
            )

            authorised = all(role in allowed_by_file.get(f, set()) for f in relevant)
            if not authorised:
                continue
            sources = [p["source_file"] for p in payloads]
            hit = relevant & set(sources)
            recalls.append(len(hit) / len(relevant))
            rank = next((i + 1 for i, s in enumerate(sources) if s in relevant), None)
            reciprocal_ranks.append(1 / rank if rank else 0.0)
            if not hit:
                misses.append({"question": item["question"], "role": role, "got": sources})

    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "k": k,
        "questions": len(golden),
        "role_query_pairs": len(golden) * len(ROLES),
        f"recall_at_{k}": round(statistics.mean(recalls), 4) if recalls else None,
        "mrr": round(statistics.mean(reciprocal_ranks), 4) if reciprocal_ranks else None,
        "latency_ms_p50": round(statistics.median(latencies_ms), 1),
        "latency_ms_p95": round(percentile(latencies_ms, 95), 1),
        "chunks_retrieved": retrieved_total,
        "chunks_leaked": leaked_total,
        "leakage_rate": round(leaked_total / retrieved_total, 4) if retrieved_total else 0.0,
        "misses": misses,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    results = evaluate(args.k)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    k = results["k"]
    print(f"Questions: {results['questions']}  |  role x query pairs: {results['role_query_pairs']}")
    print(f"Recall@{k}:     {results[f'recall_at_{k}']}")
    print(f"MRR:          {results['mrr']}")
    print(f"Latency p50:  {results['latency_ms_p50']} ms   p95: {results['latency_ms_p95']} ms")
    print(f"Leakage:      {results['chunks_leaked']}/{results['chunks_retrieved']} chunks "
          f"({results['leakage_rate']:.2%})")
    for m in results["misses"]:
        print(f"  MISS [{m['role']}] {m['question']} -> {m['got']}")
    print(f"Saved {RESULTS.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()