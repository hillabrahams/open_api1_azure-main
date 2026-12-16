"""Run tests/score_test_entries.json through analyze_entry and report mismatches
and response times (median/p95).

Calls Azure OpenAI once per entry (billed). Needs AZURE_OPENAI_* settings in
.env at the repo root.

Usage (from the repo root):
    python tests/run_score_tests.py                 # all entries
    python tests/run_score_tests.py --sce-only      # only entries with expected_sce_impact
    python tests/run_score_tests.py --tolerance 0   # require exact scores (default: +/-1)
    python tests/run_score_tests.py --out results.json
    python tests/run_score_tests.py --out results.csv   # one row per entry, for Excel
    python tests/run_score_tests.py --api-url https://<app>.azurewebsites.net --out results.csv
        # also send each entry to a running API and compare (doubles the billed calls)
"""
import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.openai_service_azure import analyze_entry, deployment_name, AzureOpenAINotConfigured  # noqa: E402

ENTRIES_FILE = Path(__file__).resolve().parent / "score_test_entries.json"
ERROR_PREFIXES = ("Error during analysis", "Request blocked", "Failed to parse")
FLAGS = ("neglect_true", "repair_true", "neutral_true", "bid_true", "sce_true")


def check_entry(case: dict, result: dict, tolerance: int) -> list[str]:
    """Return a list of human-readable mismatches (empty = pass)."""
    problems = []

    expected_score = case["expected_score"]
    if abs(result["score"] - expected_score) > tolerance:
        problems.append(f"score {result['score']} (expected {expected_score})")

    for flag, expected in case.get("expected_flags", {}).items():
        if result.get(flag) != expected:
            problems.append(f"{flag}={result.get(flag)} (expected {expected})")

    expected_impact = case.get("expected_sce_impact")
    if expected_impact is not None and result.get("sce_impact") != expected_impact:
        problems.append(f"sce_impact={result.get('sce_impact')} (expected {expected_impact})")

    return problems


def summarize_latency(seconds: list[float]) -> dict:
    """Return count, median, p95 (nearest-rank) and max for a non-empty list."""
    ordered = sorted(seconds)
    return {
        "count": len(ordered),
        "median": round(statistics.median(ordered), 3),
        "p95": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 3),
        "max": round(ordered[-1], 3),
    }


def call_api(api_url: str, case: dict, tolerance: int) -> dict:
    """Send one entry to a running API's /analyze/ endpoint and check the reply.

    score is None when the call failed, so errors are never mistaken for a 0.
    """
    start = time.perf_counter()
    result, problems = {}, []
    try:
        response = requests.post(f"{api_url.rstrip('/')}/analyze/", json={"entry": case["entry"]}, timeout=240)
        if response.ok:
            result = response.json()
        else:
            problems = [f"HTTP {response.status_code}: {response.text[:300]}"]
    except (requests.RequestException, ValueError) as e:
        problems = [f"{type(e).__name__}: {e}"]
    elapsed = time.perf_counter() - start

    if not problems and result.get("reasoning", "").startswith(ERROR_PREFIXES):
        problems = [result["reasoning"]]
    if problems:
        return {"status": "ERROR", "score": None, "elapsed_seconds": round(elapsed, 3),
                "problems": problems, "result": result}

    # Older API versions don't return sce_impact; don't count that as a mismatch.
    if "sce_impact" not in result:
        case = {k: v for k, v in case.items() if k != "expected_sce_impact"}
    problems = check_entry(case, result, tolerance)
    return {"status": "FAIL" if problems else "PASS", "score": result["score"],
            "elapsed_seconds": round(elapsed, 3), "problems": problems, "result": result}


def score_diff(r: dict):
    """API score minus local score, or None if either call failed."""
    if r["status"] == "ERROR" or r["api"]["score"] is None:
        return None
    return r["api"]["score"] - r["result"]["score"]


def print_latency(name: str, seconds: list[float]) -> None:
    if seconds:
        stats = summarize_latency(seconds)
        print(f"{name} over {stats['count']} successful calls: median {stats['median']:.2f}s, "
              f"p95 {stats['p95']:.2f}s, max {stats['max']:.2f}s")


def write_csv(path: Path, results: list[dict]) -> None:
    """Write one flat row per entry."""
    rows = []
    for r in results:
        case, result = r["case"], r["result"]
        row = {
            "deployment": r["deployment"],
            "status": r["status"],
            "elapsed_seconds": r["elapsed_seconds"],
            "expected_score": case["expected_score"],
            "score": result.get("score"),
            "confidence": result.get("confidence"),
            "expected_sce_impact": case.get("expected_sce_impact"),
            "sce_impact": result.get("sce_impact"),
            **{flag: result.get(flag) for flag in FLAGS},
            "problems": "; ".join(r["problems"]),
            "entry": case["entry"],
            "sce_excerpt": result.get("sce_excerpt"),
            "reasoning": result.get("reasoning"),
        }
        if "api" in r:
            api = r["api"]
            row.update({
                "api_status": api["status"],
                "api_score": api["score"],
                "api_score_diff": score_diff(r),
                "api_elapsed_seconds": api["elapsed_seconds"],
                "api_sce_impact": api["result"].get("sce_impact"),
                "api_problems": "; ".join(api["problems"]),
                "api_reasoning": api["result"].get("reasoning"),
            })
        rows.append(row)
    # utf-8-sig so Excel detects the encoding; newline="" is required by csv.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sce-only", action="store_true", help="only run entries that have expected_sce_impact")
    parser.add_argument("--tolerance", type=int, default=1, help="allowed score difference (default 1)")
    parser.add_argument("--out", help="write results to this file: CSV if it ends in .csv, otherwise JSON")
    parser.add_argument("--api-url", help="base URL of a running API to compare against (doubles the billed calls)")
    args = parser.parse_args()

    if args.out:
        # Fail before any billed calls if the file can't be written (e.g. open in Excel).
        try:
            with open(args.out, "a"):
                pass
        except OSError as e:
            parser.error(f"cannot write to {args.out}: {e}")

    cases = json.loads(ENTRIES_FILE.read_text(encoding="utf-8"))
    if args.sce_only:
        cases = [c for c in cases if "expected_sce_impact" in c]

    passed = failed = errored = 0
    results = []
    latencies = []  # successful calls only; errors would skew the summary

    print(f"Deployment: {deployment_name}\n")

    for i, case in enumerate(cases, 1):
        label = f"[{i:>2}/{len(cases)}] expected {case['expected_score']:>3}"
        start = time.perf_counter()
        try:
            result = analyze_entry(case["entry"])
        except AzureOpenAINotConfigured as e:
            print(f"\n{e}\nCreate a .env file in the repo root with your Azure OpenAI settings.")
            return 2
        # Wall-clock time for the whole call, including any retries and waits.
        elapsed = time.perf_counter() - start

        if result.get("reasoning", "").startswith(ERROR_PREFIXES):
            errored += 1
            status, problems = "ERROR", [result["reasoning"]]
        else:
            latencies.append(elapsed)
            problems = check_entry(case, result, args.tolerance)
            status = "PASS" if not problems else "FAIL"
            passed += status == "PASS"
            failed += status == "FAIL"

        print(f"{label}  got {result['score']:>3}  {status}  {elapsed:>5.2f}s  {case['entry'][:70]}")
        for p in problems:
            print(f"        - {p}")
        if result.get("sce_excerpt"):
            print(f"        sce_excerpt: {result['sce_excerpt']}  [sce_impact={result.get('sce_impact')}]")
        print(f"        reasoning: {result.get('reasoning')}")

        results.append({"case": case, "result": result, "status": status, "problems": problems,
                        "deployment": deployment_name, "elapsed_seconds": round(elapsed, 3)})

        if args.api_url:
            api = results[-1]["api"] = call_api(args.api_url, case, args.tolerance)
            print(f"        api: got {api['score']}  {api['status']}  {api['elapsed_seconds']:.2f}s"
                  + "".join(f"\n        api - {p}" for p in api["problems"]))

    print(f"\n{passed} passed, {failed} failed, {errored} errored "
          f"(score tolerance +/-{args.tolerance})")
    print_latency("Latency", latencies)

    if args.api_url:
        apis = [r["api"] for r in results]
        counts = [sum(a["status"] == s for a in apis) for s in ("PASS", "FAIL", "ERROR")]
        diffs = [d for d in map(score_diff, results) if d is not None]
        print(f"\nAPI {args.api_url}: {counts[0]} passed, {counts[1]} failed, {counts[2]} errored")
        print(f"API score matches local on {diffs.count(0)} of {len(diffs)} comparable entries"
              + (f", largest difference {max(map(abs, diffs))}" if diffs else ""))
        print_latency("API latency", [a["elapsed_seconds"] for a in apis if a["status"] != "ERROR"])

    if args.out:
        out_path = Path(args.out)
        if out_path.suffix.lower() == ".csv":
            write_csv(out_path, results)
        else:
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results written to {args.out}")

    return 0 if failed == 0 and errored == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
