"""Offline-ish eval harness for the story pipeline.

Runs a fixed set of sample requests through generate -> judge -> revise and
reports the numbers that actually test the thesis ("a weak model made good by
the loop"):
  - pass rate and average iterations-to-pass
  - average final score per rubric dimension
  - average improvement from draft 1 to the final draft (does the loop help?)

This makes prompt/threshold changes measurable instead of guessed at. It does
spend real API calls (each request is ~3-7 calls), so a --limit flag is provided
for a quick, cheap smoke run.

Usage:
    python eval_harness.py                # run the full sample set
    python eval_harness.py --limit 4      # run only the first 4 (cheap)
    python eval_harness.py --out runs.json  # also save raw results as JSON
"""
import argparse
import json
import statistics

from dotenv import load_dotenv

from config import RUBRIC_DIMENSIONS, THRESHOLDS, MAX_ITERATIONS
from pipeline import run_pipeline

load_dotenv()

# Fixed sample requests spanning all four categories plus a few ambiguous ones,
# so the harness exercises routing as well as generation.
SAMPLE_REQUESTS = [
    "a story about a little fox who explores a glowing cave",
    "a brave turtle who sails across the sea to find a rainbow island",
    "two best friends who learn to share a single red bicycle",
    "a new kid at school who is nervous about making friends",
    "a sleepy bunny who can't settle down at bedtime",
    "the moon singing a quiet lullaby to the sleepy hills",
    "a penguin who really wants to become a baker",
    "socks that won't stop hopping around the house",
    "a dragon who is afraid of his own hiccups",
    "a girl named Alice and her best friend Bob, who happens to be a cat",
    "a tiny star learning how to twinkle",
    "a puppy and a kitten who plan a surprise for their owner",
]


def _avg(values):
    return statistics.mean(values) if values else 0.0


def evaluate(requests, max_iters):
    """Run each request through the pipeline; collect per-run metrics."""
    results = []
    for i, req in enumerate(requests, 1):
        print(f"[{i}/{len(requests)}] {req[:60]}...", flush=True)
        try:
            category, story, trace = run_pipeline(req, max_iters)
            first, final = trace[0], trace[-1]
            results.append({
                "request": req,
                "category": category,
                "iterations": len(trace),
                "passed": final["passed"],
                "first_scores": first["scores"],
                "final_scores": final["scores"],
                "word_count": len(story.split()),
                "error": None,
            })
        except Exception as e:  # never let one bad run kill the whole eval
            print(f"    ERROR: {e}")
            results.append({"request": req, "error": str(e)})
    return results


def summarize(results):
    ok = [r for r in results if not r.get("error")]
    errors = [r for r in results if r.get("error")]
    n = len(ok)

    print("\n" + "=" * 64)
    print("EVAL SUMMARY")
    print("=" * 64)
    print(f"requests run:        {len(results)}  ({len(errors)} errored)")
    if not ok:
        print("no successful runs to summarize.")
        return

    pass_rate = _avg([1 if r["passed"] else 0 for r in ok])
    avg_iters = _avg([r["iterations"] for r in ok])
    improved = sum(1 for r in ok if r["iterations"] > 1)
    print(f"passed:              {sum(r['passed'] for r in ok)}/{n}  ({pass_rate:.0%})")
    print(f"avg iterations:      {avg_iters:.2f}  (cap = {MAX_ITERATIONS})")
    print(f"needed >1 draft:     {improved}/{n}  (the loop actually fired)")

    # Per-dimension: average final score, threshold, and the draft1->final lift.
    print(f"\n{'dimension':<22}{'final':>7}{'thresh':>8}{'lift(d1->fin)':>16}")
    print("-" * 53)
    overall_lift = []
    for dim in RUBRIC_DIMENSIONS:
        final_avg = _avg([r["final_scores"][dim] for r in ok])
        lift = _avg([r["final_scores"][dim] - r["first_scores"][dim] for r in ok])
        overall_lift.append(lift)
        print(f"{dim:<22}{final_avg:>7.2f}{THRESHOLDS[dim]:>8}{lift:>+16.2f}")
    print("-" * 53)
    print(f"{'overall avg lift':<22}{'':>7}{'':>8}{_avg(overall_lift):>+16.2f}")

    # Category distribution, to sanity-check routing.
    cats = {}
    for r in ok:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print("\ncategory routing: " + ", ".join(f"{k}={v}" for k, v in sorted(cats.items())))

    if errors:
        print("\nerrored requests:")
        for r in errors:
            print(f"  - {r['request'][:50]}: {r['error']}")


def main():
    parser = argparse.ArgumentParser(description="Eval harness for the story pipeline.")
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N sample requests (cheaper).")
    parser.add_argument("--max-iters", type=int, default=MAX_ITERATIONS,
                        help="override max revise iterations for this run.")
    parser.add_argument("--out", type=str, default=None,
                        help="path to save raw per-run results as JSON.")
    args = parser.parse_args()

    requests = SAMPLE_REQUESTS[: args.limit] if args.limit else SAMPLE_REQUESTS
    est = len(requests) * 2  # ~2 calls per draft, at least 1 draft + classify
    print(f"Running {len(requests)} requests (roughly {est}-{est * 3} model calls)...\n")

    results = evaluate(requests, args.max_iters)
    summarize(results)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nraw results saved to {args.out}")


if __name__ == "__main__":
    main()
