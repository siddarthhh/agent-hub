"""Run the eval set against several models and compare them.

    python -m evals.run_evals --models claude gemini ollama

Scores per case:
* tools_ok      every expected tool was called and no forbidden tool was called
* customers_ok  the structured answer names exactly the expected customers
* valid         the model produced a valid AgentAnswer (structured output worked)
Also records latency and total tokens. With LANGSMITH_TRACING=true every run is traced in
LangSmith, tagged with the model profile and case id, so failures can be inspected step by step.

Each run uses a fresh SQLite database so follow-up tasks from one model don't leak into the next.
"""

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path

from agent_hub import db
from agent_hub.graph import build_graph, token_usage, tools_called
from agent_hub.llm import get_model, model_profiles
from agent_hub.tools import load_tools

HERE = Path(__file__).parent


def load_cases() -> list[dict]:
    return [json.loads(line) for line in (HERE / "dataset.jsonl").read_text().splitlines() if line]


def score(case: dict, called: list[str], customers: list[str] | None) -> dict:
    tools_ok = set(case["expect_tools"]) <= set(called) and not (
        set(case["forbid_tools"]) & set(called)
    )
    customers_ok = customers is not None and set(customers) == set(case["expect_customers"])
    return {"tools_ok": tools_ok, "customers_ok": customers_ok, "valid": customers is not None}


async def run_case(graph, case: dict, profile: str) -> dict:
    start = time.perf_counter()
    error = None
    try:
        state = await graph.ainvoke(
            {"messages": [("user", case["question"])]},
            config={
                "configurable": {"thread_id": f"{profile}-{case['id']}"},
                "recursion_limit": 12,
                "tags": ["eval", profile],
                "metadata": {"case_id": case["id"], "model_profile": profile},
            },
        )
        answer = state.get("structured_response")
        customers = answer.customers if answer else None
        called, tokens = tools_called(state), token_usage(state)
    except Exception as exc:  # noqa: BLE001 - one failing case must not stop the run
        state, customers, called, tokens, error = {}, None, [], 0, repr(exc)[:200]
    latency = time.perf_counter() - start
    return {
        "id": case["id"],
        "called": called,
        "customers": customers,
        "latency_s": round(latency, 2),
        "tokens": tokens,
        "error": error,
        **score(case, called, customers),
    }


async def run_model(profile: str, cases: list[dict]) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        db.init_db(f"sqlite:///{tmp}/eval.db")
        graph = build_graph(get_model(profile), await load_tools())
        return [await run_case(graph, c, profile) for c in cases]


def summary_row(profile: str, results: list[dict]) -> dict:
    n = len(results)
    return {
        "model": model_profiles().get(profile, profile),
        "tool_accuracy": sum(r["tools_ok"] for r in results) / n,
        "answer_accuracy": sum(r["customers_ok"] for r in results) / n,
        "valid_output": sum(r["valid"] for r in results) / n,
        "median_latency_s": statistics.median(r["latency_s"] for r in results),
        "avg_tokens": round(sum(r["tokens"] for r in results) / n),
        "errors": sum(1 for r in results if r["error"]),
    }


def to_markdown(rows: list[dict]) -> str:
    head = "| Model | Tool choice | Answer | Valid output | Median latency | Avg tokens | Errors |"
    sep = "| --- | --- | --- | --- | --- | --- | --- |"
    lines = [
        f"| {r['model']} | {r['tool_accuracy']:.0%} | {r['answer_accuracy']:.0%} | "
        f"{r['valid_output']:.0%} | {r['median_latency_s']:.1f} s | {r['avg_tokens']} | {r['errors']} |"
        for r in rows
    ]
    return "\n".join([head, sep, *lines])


async def main(profiles: list[str]) -> None:
    cases = load_cases()
    report = {"run_at": datetime.now().isoformat(timespec="seconds"), "cases": len(cases)}
    rows = []
    for profile in profiles:
        print(f"Running {len(cases)} cases on {profile} ...")
        results = await run_model(profile, cases)
        report[profile] = results
        rows.append(summary_row(profile, results))
    out = HERE / "results" / f"{datetime.now():%Y%m%d-%H%M}.json"
    out.write_text(json.dumps({**report, "summary": rows}, indent=2, default=str))
    print()
    print(to_markdown(rows))
    print(f"\nDetails: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["claude", "gemini", "ollama"])
    asyncio.run(main(parser.parse_args().models))
