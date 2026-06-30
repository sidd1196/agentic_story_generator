"""Streamlit UI for the bedtime story generator.

Reuses the exact same components as the CLI (storyteller, judge, config, llm) -
this file is only the presentation layer. It shows the generate -> judge ->
revise loop visually (each draft's rubric scores + feedback) and lets the user
refine the final story with plain-language change requests.

Run locally:   streamlit run app.py
Deploy:        push to GitHub, then on Streamlit Community Cloud set the secret
               OPENAI_API_KEY in the app's "Secrets" settings.
"""
import os

import streamlit as st
from dotenv import load_dotenv

from config import (
    MAX_ITERATIONS,
    RUBRIC_DIMENSIONS,
    THRESHOLDS,
    CATEGORIES,
)
from pipeline import run_pipeline, run_revision
from agents import BlockedRequestError

# --- API key resolution ------------------------------------------------------
# Local dev: read from .env. Streamlit Cloud: read from st.secrets and mirror it
# into the environment so llm.call_model's os.getenv("OPENAI_API_KEY") works.
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    try:
        if "OPENAI_API_KEY" in st.secrets:
            os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass  # no secrets file present; handled by the check below


st.set_page_config(page_title="Bedtime Story Generator", layout="centered")


# --- Helpers -----------------------------------------------------------------
def render_scores(scores: dict) -> None:
    """Show each rubric dimension as a metric. Dimensions below their threshold
    show a red 'need >= N' note; passing ones show just the score."""
    cols = st.columns(len(RUBRIC_DIMENSIONS))
    for col, dim in zip(cols, RUBRIC_DIMENSIONS):
        ok = scores[dim] >= THRESHOLDS[dim]
        label = dim.replace("_", " ")
        col.metric(
            label=label,
            value=f"{scores[dim]}/5",
            delta=None if ok else f"need >= {THRESHOLDS[dim]}",
            delta_color="inverse",
        )


def reset_state() -> None:
    for key in ("request", "category", "story", "trace", "revisions"):
        st.session_state.pop(key, None)


# --- Sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    max_iters = st.slider(
        "Max revise iterations",
        min_value=1, max_value=5, value=MAX_ITERATIONS,
        help="How many generate -> judge -> revise rounds before the loop stops.",
    )
    st.caption("Categories: " + ", ".join(CATEGORIES))
    st.divider()
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not found. Add it to .env (local) or to "
                 "Streamlit secrets (cloud).")
    else:
        st.success("API key loaded.")
    if st.button("Start over", use_container_width=True):
        reset_state()
        st.rerun()


# --- Header ------------------------------------------------------------------
st.title("Bedtime Story Generator")

# --- Step 1: request ---------------------------------------------------------
request = st.text_input(
    "What kind of story do you want to hear?",
    placeholder="e.g. a story about a shy dragon who makes a new friend",
)

if st.button("Tell me a story", type="primary", disabled=not request.strip()):
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Cannot generate: no OPENAI_API_KEY configured.")
    else:
        try:
            with st.spinner("Writing and refining your story..."):
                category, story, trace = run_pipeline(request.strip(), max_iters)
            st.session_state.request = request.strip()
            st.session_state.category = category
            st.session_state.story = story
            st.session_state.trace = trace
            st.session_state.revisions = []
        except BlockedRequestError as e:  # input safety gate refused the request
            st.warning(e.message)
        except Exception as e:  # surface auth / rate-limit / network errors cleanly
            st.error(f"Something went wrong calling the model:\n\n{e}")


# --- Render results (persisted across reruns) --------------------------------
if st.session_state.get("story"):
    st.divider()
    st.markdown(f"**Detected category:** `{st.session_state.category}`")

    # Iteration trace - watch the story improve draft by draft.
    with st.expander("See how the story was judged & improved", expanded=True):
        for step in st.session_state.trace:
            status = "passed" if step["passed"] else "revised"
            st.markdown(f"**Draft {step['draft']} - {status}**")
            render_scores(step["scores"])
            if step["feedback"] and not step["passed"]:
                st.caption(f"Judge feedback applied to next draft: {step['feedback']}")
            st.markdown("")

    # Final story.
    st.subheader("Your story")
    st.write(st.session_state.story)

    # Any applied revisions, newest last.
    for rev in st.session_state.get("revisions", []):
        st.divider()
        st.caption(f"You asked: *{rev['request']}*")
        with st.expander("Judge scores for this revision"):
            render_scores(rev["scores"])
            if rev["feedback"]:
                st.caption(f"Judge note: {rev['feedback']}")
        st.subheader("Updated story")
        st.write(rev["story"])

    # --- Step 2: plain-language revision -------------------------------------
    st.divider()
    change = st.text_input(
        "Want to change anything? Describe it in plain language:",
        placeholder="e.g. make the dragon purple and add a friendly frog",
        key="change_input",
    )
    if st.button("Apply change", disabled=not change.strip()):
        try:
            current = (
                st.session_state.revisions[-1]["story"]
                if st.session_state.get("revisions")
                else st.session_state.story
            )
            with st.spinner("Revising..."):
                new_story, verdict = run_revision(
                    st.session_state.request,
                    st.session_state.category,
                    change.strip(),
                    current,
                )
            st.session_state.revisions.append({
                "request": change.strip(),
                "story": new_story,
                "scores": verdict["scores"],
                "passed": verdict["passed"],
                "feedback": verdict["feedback"],
            })
            st.rerun()
        except BlockedRequestError as e:  # input safety gate refused the change
            st.warning(e.message)
        except Exception as e:
            st.error(f"Revision failed:\n\n{e}")
