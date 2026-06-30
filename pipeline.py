"""The generate -> judge -> revise loop, in one place.

Extracted so the CLI (main.py), the UI (app.py), and the eval harness
(eval_harness.py) all share the exact same logic instead of each keeping their
own copy. The only difference between callers is presentation, handled via the
optional `on_draft` callback.
"""
from config import MAX_ITERATIONS
from agents import classify, generate, judge, screen_request


def run_pipeline(request: str, max_iters: int = MAX_ITERATIONS, on_draft=None):
    """Classify, then generate -> judge -> revise until pass or max_iters.

    Args:
        request: the user's story request.
        max_iters: how many generate/judge rounds to allow.
        on_draft: optional callback(category, step) invoked after each draft is
            judged, so a caller can render progress live (the CLI prints; the UI
            could stream). `step` is the same dict appended to the trace.

    Returns:
        (category, final_story, trace) where trace is a list of per-draft dicts:
        {"draft": int, "scores": {...}, "passed": bool, "feedback": str}.

    Raises:
        BlockedRequestError: if the input safety gate rejects the request.
    """
    screen_request(request)  # input safety gate - raises if inappropriate
    category = classify(request)
    story = None
    feedback = None
    trace = []

    for i in range(1, max_iters + 1):
        story = generate(request, category, feedback=feedback, previous_draft=story)
        verdict = judge(request, story)
        step = {
            "draft": i,
            "scores": verdict["scores"],
            "passed": verdict["passed"],
            "feedback": verdict["feedback"],
        }
        trace.append(step)
        if on_draft is not None:
            on_draft(category, step)
        if verdict["passed"]:
            break
        feedback = verdict["feedback"]  # carry the critique into the next draft

    return category, story, trace


def run_revision(request: str, category: str, change: str, previous_draft: str):
    """Apply one plain-language change request: screen, revise, judge.

    Shared by the CLI and the UI so both screen change requests the same way
    (a user could ask for an unsafe edit, not just an unsafe initial request).

    Returns (story, verdict). Raises BlockedRequestError if the change is
    inappropriate.
    """
    screen_request(change)  # changes are screened too, not just initial requests
    story = generate(request, category, feedback=change, previous_draft=previous_draft)
    verdict = judge(request, story)
    return story, verdict
