"""Evaluate the running API against labeled answers, citations, and tool use."""

import argparse
import json
import math
import platform
import re
import statistics
import time
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx

HYPHENS = str.maketrans({"‐": "-", "‑": "-"})


def evaluate(client: httpx.Client, case: dict) -> dict:
    started = time.perf_counter()
    record = {
        key: case[key] for key in ("id", "category", "question", "reference_answer")
    }
    record["expected_evidence"] = case["evidence"]
    try:
        response = client.post("/ask", json={"question": case["question"]})
        response.raise_for_status()
    except httpx.HTTPError as exc:
        record.update(
            error=str(exc),
            correct=False,
            required_tool_used=False,
            retrieval_hit=False if case["evidence"] else None,
        )
    else:
        result = response.json()
        normalized_answer = unicodedata.normalize("NFKC", result["answer"]).translate(
            HYPHENS
        )
        retrieved = {
            f"[{hit['source']} p.{hit['page']}]" for hit in result["retrieved"]
        }
        expected = set(case["evidence"])
        record.update(
            answer=result["answer"],
            citations=result["citations"],
            retrieved_evidence=sorted(retrieved),
            tool_calls=result["tool_calls"],
            required_tool_used=case["required_tool"] in result["tool_calls"],
            retrieval_hit=expected <= retrieved if expected else None,
            correct=(
                not result["abstained"]
                and expected <= set(result["citations"])
                and all(
                    re.search(pattern, normalized_answer, re.IGNORECASE)
                    for pattern in case["patterns"]
                )
                if expected
                else result["abstained"]
            ),
        )
    record["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return record


def summarize(records: list[dict]) -> dict:
    latencies = sorted(row["latency_ms"] for row in records if "error" not in row)
    eligible = [row for row in records if row["retrieval_hit"] is not None]
    categories = sorted({row["category"] for row in records})
    return {
        "questions": len(records),
        "request_errors": sum("error" in row for row in records),
        "retrieval_hits": sum(row["retrieval_hit"] for row in eligible),
        "retrieval_eligible": len(eligible),
        "retrieval_hit_rate": round(
            sum(row["retrieval_hit"] for row in eligible) / len(eligible), 4
        )
        if eligible
        else None,
        "correct_answers": sum(row["correct"] for row in records),
        "answer_accuracy": round(
            sum(row["correct"] for row in records) / len(records), 4
        ),
        "required_tool_used": sum(row["required_tool_used"] for row in records),
        "latency_ms": {
            "median": round(statistics.median(latencies), 2) if latencies else None,
            "p95": latencies[math.ceil(0.95 * len(latencies)) - 1]
            if latencies
            else None,
            "mean": round(statistics.mean(latencies), 2) if latencies else None,
        },
        "by_category": {
            category: {
                "questions": sum(row["category"] == category for row in records),
                "correct": sum(
                    row["category"] == category and row["correct"] for row in records
                ),
                "required_tool_used": sum(
                    row["category"] == category and row["required_tool_used"]
                    for row in records
                ),
            }
            for category in categories
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).with_name("questions.jsonl")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("evaluation/results.local.json")
    )
    parser.add_argument(
        "--timeout", type=float, default=90.0, help="Request timeout in seconds"
    )
    parser.add_argument(
        "--limit", type=int, help="Use only the first N cases for a smoke evaluation"
    )
    args = parser.parse_args()

    cases = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        parser.error("The dataset must contain at least one case and unique IDs")

    with httpx.Client(base_url=args.url, timeout=args.timeout) as client:
        health = client.get("/health")
        health.raise_for_status()
        warmup = client.post(
            "/ask", json={"question": "Which guide covers the charging dock?"}
        )
        warmup.raise_for_status()
        records = []
        for case in cases:
            record = evaluate(client, case)
            records.append(record)
            if "error" in record:
                outcome = "error"
            else:
                outcome = "pass" if record["correct"] else "miss"
            print(f"{case['id']} {outcome} {record['latency_ms']:.0f} ms", flush=True)

    summary = summarize(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "client_platform": f"{platform.system()} {platform.machine()}",
        "service": health.json(),
        "dataset": args.dataset.name,
        "case_counts": dict(Counter(case["category"] for case in cases)),
        "summary": summary,
        "cases": records,
    }
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if summary["request_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
