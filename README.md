# Bedtime Story Generator - Hippocratic AI Take-Home

**Live demo:** https://agenticstorygenerator-fc3arjhhcuysu4mkstwaat.streamlit.app/

A CLI and Streamlit web app that turn any simple request into a bedtime story
for kids ages 5-10. The model is fixed and deliberately weak (`gpt-3.5-turbo` on
the legacy SDK, which the assignment doesn't allow changing), so the quality
comes from the **agent loop around the model, not the model itself**: an input
safety gate screens the request, a storyteller routes it to a category and
writes a draft, an LLM judge scores the draft against an explicit rubric, and
the storyteller revises on that feedback. Repeating that loop a few times lifts a
mediocre first draft into a solid, age-appropriate, safe story.

## Highlights

- **Generate -> judge -> revise loop** with a multi-dimension rubric, where the
  pass/fail is decided in code rather than trusted from the model.
- **Two-layer input safety gate** (keyword blocklist + LLM gate) that refuses
  unsafe requests at the door, on top of the output-side safety score.
- **Eval harness** that runs fixed sample requests and reports the loop's
  draft-1 -> final lift, so the "weak model made good" claim is measured, not asserted.
- **Research-informed bedtime craft** baked into the prompts (show-don't-tell,
  soothing pacing, sensory and sound words, a sleepy wind-down), with a
  per-category few-shot example story to lock the voice.
- **Two front-ends over one shared pipeline**: an interactive CLI and a Streamlit
  web app, plus production touches (request timeout, retries, defensive parsing).

## Design

Three roles live in one module, `agents.py` (split into clearly labelled
sections), all sharing one model wrapper and one config file. In flow order:

- **Safety gate** (`agents.py` - section 1) - defense-in-depth on the *input*.
  Even though the prompts and Judge keep output safe, an inappropriate request
  is refused at the door (with a gentle, child-friendly redirect) instead of
  silently sanitized. Two layers: a free, instant keyword blocklist (whole-word
  matched, so "warm" doesn't trip "war"), then a strict LLM gate for anything
  subtler. It fails *open* on an API error, trusting the Judge as the
  output-side backstop. Change requests are screened too, not just the first.
- **Storyteller** (`agents.py` - section 2)
  - `classify(request)` routes the request to one of four categories
    (`adventure`, `friendship`, `calm_bedtime`, `silly`); unknown -> safe default.
  - Each category has a **distinct system prompt** - a shared set of craft rules
    (age, story arc, safety, length) plus a category-specific voice and "shape of
    problem." A calm bedtime story and a silly story genuinely read differently.
  - `generate(...)` writes a fresh draft, or - when given feedback and the prior
    draft - **revises** rather than starting over.
- **Judge** (`agents.py` - section 3)
  - Scores five independent dimensions 1-5: `age_appropriateness`,
    `arc_completeness`, `vocabulary_level`, `safety` (kept **separate** from
    quality), and `length`.
  - Returns **strict JSON** with per-dimension scores, a `passed` boolean, and a
    short, **actionable** `feedback` string the storyteller can act on directly.
  - **Defensive parsing:** strips code fences, retries once on malformed JSON,
    and finally falls back to a fail-with-generic-feedback verdict - so a bad
    JSON response from 3.5-turbo never crashes the program.
  - The pass/fail decision is **recomputed in code** from scores vs. thresholds
    in `config.py`; the model's self-reported `passed` is not trusted. Safety has
    a strict threshold (must be 5).
  - A **deterministic craft gate** runs alongside the rubric: it counts
    spelled-out sound words in code (animal sounds like "quack", drawn-out ones
    like "Shhhh"/"yawwwn") and fails a draft with too few, so the revise loop is
    forced to add them rather than relying on the model to obey the prompt.
- **Orchestrator** (`pipeline.py`, driven by `main.py` / `app.py`)
  - `pipeline.py` holds the shared generate -> judge -> revise loop. `main.py`
    (CLI) and `app.py` (Streamlit UI) both call it, so there is one loop, not
    three copies; each just renders the **visible iteration trace** differently.
  - Both front-ends then accept **plain-language change requests** and run them
    back through generate -> judge, so you can keep refining interactively.

`config.py` is the single source of truth for the model string, loop limit,
category list, length target, and rubric thresholds. `llm.py` holds the original
`call_model` (legacy SDK, `gpt-3.5-turbo`) with one addition - an *optional*
system-prompt argument; with no system prompt its behavior is identical to the
provided skeleton.

## Storytelling craft 

Getting a *good*, genuinely sleepy story out of a weak model is mostly about the
prompt. Beyond the structural rubric, the storyteller prompts bake in techniques
drawn from guidance on what makes a children's bedtime story calming and
age-appropriate. These live in `agents.py`: the shared `_BASE_RULES` (applied to
every category) plus extra emphasis in the `calm_bedtime` prompt.

Applied to **every** story (`_BASE_RULES`):

- **Show, don't tell** - convey feelings through actions, faces, and dialogue
  ("her tail drooped") instead of naming them ("she felt sad").
- **Soothing, predictable pacing** - short rhythmic sentences, gentle repetition,
  and soft alliteration, so the child can anticipate what comes next.
- **Relatable, low-stakes heroes** - a child or friendly animal facing a small
  problem the listener can imagine solving alongside them.
- **Sensory grounding** - cozy details like warm milk, a soft blanket, the
  steady patter of rain.
- **Gentle sound words (onomatopoeia)** - drawn-out sounds like "shhhh", "hush",
  the "swish" of leaves, or a sleepy "yawwwn", so the story is soothing to hear.
- **A sleepy wind-down ending** - the hero grows sleepy, yawns, settles, and
  drifts off to rest.
- **Minimal movement** - never asks the child to sit up, point, or move, since
  the goal is falling asleep.

Layered on top for the **`calm_bedtime`** category (the strongest sleep tools):

- **A repeated soothing refrain** - a gentle chorus that recurs through the
  story as a hypnotic anchor for a tired mind.
- **Soft drawn-out soothing sounds** - "Shhhh", "hush now", a gentle "hmmmm",
  so the story itself sounds like drifting off to sleep.
- **An embedded deep-breath moment** - the character takes a slow breath,
  inviting the listening child to breathe along.
- **The "yawn effect"** - yawns written into the character, since yawning is
  contagious even when only heard.

On top of these rules, each category prompt ends with a short **worked example
story (few-shot)**. A weak model imitates a concrete example far more reliably
than it follows a list of rules, so the example shows the category's voice plus
all the craft above (show-don't-tell, simple words, sound words, the sleepy
wind-down) for the model to copy, while the instructions tell it to write a new
original story rather than reuse the sample.

## Block diagram

A safety gate guards the door; then two workers and one loop: the Storyteller
writes, the Judge scores, and a story that isn't good enough goes back to be
rewritten with the Judge's feedback.

```mermaid
flowchart TD
    User[User request] --> Gate{Safety gate: appropriate?}
    Gate -->|no| Redirect[Gentle redirect, no story generated]
    Gate -->|yes| Story[Storyteller writes a draft]
    Story --> Judge{Judge: good enough?}
    Judge -->|no, here's feedback| Story
    Judge -->|yes| Final[Final story]
    Final -->|user asks for a change| Gate
```

The loop stops when the Judge passes the story or the max iteration count is
reached. Note the change-request arrow returns through the gate too - edits are
screened, not just the initial request. `config.py` (thresholds, limits,
categories, blocklist) and `llm.py` (the single `gpt-3.5-turbo` call) are shared
plumbing used by every step - left out of the diagram to keep the flow clear.

### Inside the Storyteller

It first routes the request to a category, picks that category's system prompt,
then either writes a fresh story or revises the previous draft when feedback was
supplied.

```mermaid
flowchart TD
    In[request + optional feedback & previous draft] --> Cls[classify: ask model for a category]
    Cls --> Known{known category?}
    Known -->|yes| Pick[use that category's system prompt]
    Known -->|no| Def[fall back to default category]
    Def --> Pick
    Pick --> Mode{feedback given?}
    Mode -->|no| Fresh[build a write-new-story prompt]
    Mode -->|yes| Rev[build a revise-with-feedback prompt]
    Fresh --> Gen[call model]
    Rev --> Gen
    Gen --> Out[draft story]
```

### Inside the Judge

It builds a strict-JSON rubric prompt, then parses defensively: bad JSON is
retried once, and if it still fails the Judge returns a safe fail-verdict so the
program never crashes. The final pass/fail is decided in code from the scores,
not taken from the model's own word.

```mermaid
flowchart TD
    In[request + story] --> Build[build rubric prompt: 5 dimensions, strict JSON only]
    Build --> Call[call model]
    Call --> Parse{parse JSON / strip code fences}
    Parse -->|ok| Norm[clamp scores 1-5 + recompute passed from thresholds]
    Parse -->|fails| Retry{already retried?}
    Retry -->|no| Call
    Retry -->|yes| Fallback[safe fallback: fail + generic feedback]
    Norm --> Out[scores + passed + feedback]
    Fallback --> Out
```

## How to run

```bash
# 1. Install dependencies (legacy OpenAI SDK is required)
pip install -r requirements.txt

# 2. Provide your API key (never committed - .env is gitignored)
cp .env.example .env
#   then edit .env and set OPENAI_API_KEY=sk-...

# 3a. Run the CLI
python main.py

# 3b. ...or the web UI
streamlit run app.py
```

You'll be asked what kind of story you want. The program prints each draft's
rubric scores and the judge's feedback, then the final story, then lets you
request changes in plain language until you're done.

## Measuring the loop (eval harness)

The core idea - "a weak model made good by the loop" - is only credible if the
loop demonstrably improves stories. `eval_harness.py` runs a fixed set of sample
requests through the pipeline and reports the numbers that test it: pass rate,
average iterations-to-pass, and the **draft-1 -> final lift** per rubric dimension
(how much each score rose because of revision).

```bash
python eval_harness.py            # full sample set
python eval_harness.py --limit 4  # cheap smoke run (fewer API calls)
python eval_harness.py --out runs.json   # also save raw per-run results
```

A positive overall lift is the evidence that revision - not the base model - is
doing the work. (This is a first version; the natural next step is to grow it
into a regression gate run on every prompt change.)

## Project structure

```
Hippocratic_AI/
  main.py            # entry point - interactive CLI
  app.py             # entry point - Streamlit web UI
  eval_harness.py    # entry point - batch eval over sample requests
  pipeline.py        # shared generate -> judge -> revise loop
  agents.py          # the 3 LLM steps: safety gate + storyteller + judge
  llm.py             # call_model wrapper (legacy SDK, retries, timeout)
  config.py          # single source of truth (model, thresholds, limits, ...)
  requirements.txt   # openai<1.0, python-dotenv, streamlit
  .env.example       # template for OPENAI_API_KEY (copy to .env)
  .gitignore         # ignores .env, caches, OS noise
  README.md
```

Seven Python files: **3 entry points** (the things you run) over **4 library
modules**. The modules form a clean one-directional stack - dependencies only
ever point downward, so there are no import cycles:

```
entry points   main.py, app.py, eval_harness.py
                   |  (use)
                   v
pipeline.py    the generate -> judge -> revise loop
                   |  (composes)
                   v
agents.py      safety gate, storyteller, judge   (the 3 LLM steps)
                   |  (call)
                   v
llm.py         call_model  (the single gpt-3.5-turbo call)
                   |  (reads)
                   v
config.py      constants only (no imports)
```

### What each file contains

| File              | Role                                                            |
| ----------------- | --------------------------------------------------------------- |
| `main.py`         | CLI entry point: prompts for a request, prints the per-draft trace, runs the interactive revise loop |
| `app.py`          | Streamlit web UI over the same pipeline (score panels + plain-language revisions) |
| `eval_harness.py` | batch eval: runs sample requests, reports pass rate / iterations / draft-1->final lift |
| `pipeline.py`     | the shared generate->judge->revise loop (`run_pipeline`, `run_revision`); used by all 3 entry points |
| `agents.py`       | the 3 LLM steps in one module, 3 labelled sections: **safety gate** (`screen_request`), **storyteller** (`classify`, `generate`), **judge** (`judge`) |
| `llm.py`          | `call_model` - the preserved legacy-SDK call (`gpt-3.5-turbo`) plus optional system prompt, request timeout, and retry-with-backoff |
| `config.py`       | single source of truth: model string, temperatures, `MAX_ITERATIONS`, categories, rubric `THRESHOLDS`, safety blocklist |
| `requirements.txt`| `openai<1.0`, `python-dotenv`, `streamlit`                      |
| `.env.example`    | template for `OPENAI_API_KEY` (copy to `.env`)                  |
| `.gitignore`      | ignores `.env`, caches, OS noise                                |

## Limitations & future improvements

Honest about where it's weak and what I'd build next:

- **Make the judge less subjective.** Four of the five rubric dimensions are the
  model's opinion, and `gpt-3.5-turbo` grades itself leniently (in testing it
  passed stories containing a few above-level words). The highest-value fix is
  to replace subjective scores with objective ones where one exists: a
  Flesch-Kincaid reading-level check for `vocabulary_level`, and a
  banned-words/topics gate as a hard floor for `safety`, leaving the LLM judge
  only for genuinely fuzzy dimensions like arc.
- **Extend deterministic craft enforcement.** Sound words are already enforced
  in code (a draft with too few fails and is revised). The same idea could cover
  structure and length so a too-short draft can't be "fixed" by padding, and
  vocabulary via a readability score - turning more of the rubric from the
  model's lenient opinion into measured checks.
- **Cost, latency, and observability.** Each story is roughly 4-8 model calls
  (gate, classify, generate, judge per iteration). Folding `classify` into the
  first generate call, caching, and streaming would cut cost and wait time; and
  logging per-run scores, iterations, latency, and token cost (built on the eval
  harness) would make quality and spend monitorable in production.
- **Multimodality.** Add an illustration (image model) or audio narration (TTS)
  as separate components, leaving the constrained `gpt-3.5-turbo` story model
  untouched, so the bedtime story can be seen or heard, not just read.

## Notes & constraints honored

- Model string `gpt-3.5-turbo` and the legacy `openai<1.0` SDK are unchanged.
- API key is read from `os.getenv("OPENAI_API_KEY")` via `python-dotenv`; it is
  never hardcoded, and `.env` is gitignored.
