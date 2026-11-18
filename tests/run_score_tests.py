"""Run tests/score_test_entries.json through analyze_entry and report mismatches.

Calls Azure OpenAI once per entry (billed). Needs AZURE_OPENAI_* settings in
.env at the repo root.

Usage (from the repo root):
    python tests/run_score_tests.py                 # all entries
    python tests/run_score_tests.py --sce-only      # only entries with expected_sce_impact
    python tests/run_score_tests.py --tolerance 0   # require exact scores (default: +/-1)
    python tests/run_score_tests.py --out results.json
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.openai_service_azure import analyze_entry, AzureOpenAINotConfigured  # noqa: E402

ENTRIES_FILE = Path(__file__).resolve().parent / "score_test_entries.json"
ERROR_PREFIXES = ("Error during analysis", "Request blocked", "Failed to parse")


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sce-only", action="store_true", help="only run entries that have expected_sce_impact")
    parser.add_argument("--tolerance", type=int, default=1, help="allowed score difference (default 1)")
    parser.add_argument("--out", help="write full results to this JSON file")
    args = parser.parse_args()

    cases = json.loads(ENTRIES_FILE.read_text(encoding="utf-8"))
    if args.sce_only:
        cases = [c for c in cases if "expected_sce_impact" in c]

    passed = failed = errored = 0
    results = []

    for i, case in enumerate(cases, 1):
        label = f"[{i:>2}/{len(cases)}] expected {case['expected_score']:>3}"
        try:
            result = analyze_entry(case["entry"])
        except AzureOpenAINotConfigured as e:
            print(f"\n{e}\nCreate a .env file in the repo root with your Azure OpenAI settings.")
            return 2

        if result.get("reasoning", "").startswith(ERROR_PREFIXES):
            errored += 1
            status, problems = "ERROR", [result["reasoning"]]
        else:
            problems = check_entry(case, result, args.tolerance)
            status = "PASS" if not problems else "FAIL"
            passed += status == "PASS"
            failed += status == "FAIL"

        print(f"{label}  got {result['score']:>3}  {status}  {case['entry'][:70]}")
        for p in problems:
            print(f"        - {p}")
        if status != "PASS" and result.get("sce_excerpt"):
            print(f"        sce_excerpt: {result['sce_excerpt']}")
        if status != "PASS":
            print(f"        reasoning: {result.get('reasoning')}")

        results.append({"case": case, "result": result, "status": status, "problems": problems})

    print(f"\n{passed} passed, {failed} failed, {errored} errored "
          f"(score tolerance +/-{args.tolerance})")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Full results written to {args.out}")

    return 0 if failed == 0 and errored == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
