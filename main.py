import os

from dotenv import load_dotenv

from config import MAX_ITERATIONS, RUBRIC_DIMENSIONS, THRESHOLDS
from pipeline import run_pipeline, run_revision
from agents import BlockedRequestError

"""
Before submitting the assignment, describe here in a few sentences what you would have built next if you spent 2 more hours on this project:

With two more hours I'd: (1) Replace the LLM's subjective vocabulary score with an objective
readability metric (Flesch-Kincaid grade level) and add a banned-words gate for safety, so the
two most checkable dimensions stop relying on a weak model grading itself. (2) Add response
caching keyed on (request, category, feedback) so the revise loop never re-pays for an identical
generation, and give each category one or two few-shot example stories to lock its tone (silly
and calm drift the most). (3) Have the judge return per-dimension feedback rather than one
blended string, so each revision targets precisely the weakest dimension. (A first eval harness
already exists in eval_harness.py - I'd grow it into a regression gate run on every prompt change.)
"""

load_dotenv()  # read OPENAI_API_KEY (and anything else) from .env at startup


def _print_scores(scores: dict) -> None:
    """Render the judge's per-dimension scores with an ok/LOW flag vs threshold."""
    parts = []
    for dim in RUBRIC_DIMENSIONS:
        flag = "ok" if scores[dim] >= THRESHOLDS[dim] else "LOW"
        parts.append(f"{dim}={scores[dim]}/5[{flag}]")
    print("  scores: " + ", ".join(parts))


def run_loop(request: str):
    """Run the shared pipeline, printing a live trace for every draft so a
    reviewer can watch the story improve across iterations.
    """
    printed_category = {"done": False}

    def on_draft(category, step):
        if not printed_category["done"]:
            print(f"\n[category detected: {category}]")
            printed_category["done"] = True
        print(f"\n--- Draft {step['draft']} ---")
        _print_scores(step["scores"])
        print(f"  passed: {step['passed']}")
        if step["feedback"]:
            print(f"  feedback: {step['feedback']}")

    category, story, trace = run_pipeline(request, MAX_ITERATIONS, on_draft=on_draft)

    if trace and trace[-1]["passed"]:
        print(f"\n[passed on draft {trace[-1]['draft']}]")
    else:
        print(f"\n[reached max iterations ({MAX_ITERATIONS}); returning best effort]")

    return category, story


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("WARNING: OPENAI_API_KEY is not set. "
              "Copy .env.example to .env and add your key, then re-run.\n")

    request = input("What kind of story do you want to hear? ").strip()
    try:
        category, story = run_loop(request)
    except BlockedRequestError as e:
        print("\n" + e.message)
        return

    print("\n" + "=" * 64)
    print("FINAL STORY")
    print("=" * 64)
    print(story)

    # --- Interactive revision: plain-language change requests ----------------
    # Each change is screened, then fed back through generate -> judge once, so
    # the user can keep refining the story until they're happy.
    while True:
        print("\n" + "-" * 64)
        change = input(
            "Want to change anything? Describe it in your own words, "
            "or just press Enter to finish: "
        ).strip()
        if not change:
            print("\nSweet dreams!")
            break

        try:
            story, verdict = run_revision(request, category, change, story)
        except BlockedRequestError as e:
            print("\n" + e.message)
            continue

        print()
        _print_scores(verdict["scores"])
        print(f"  passed: {verdict['passed']}")
        if verdict["feedback"]:
            print(f"  judge feedback: {verdict['feedback']}")

        print("\n" + "=" * 64)
        print("UPDATED STORY")
        print("=" * 64)
        print(story)


if __name__ == "__main__":
    main()
