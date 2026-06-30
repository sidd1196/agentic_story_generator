"""Single source of truth for everything tunable in the system.

Keeping the model string, loop limits, category list, and rubric thresholds in
one place means the rest of the code never hardcodes a magic number, and a
reviewer can re-tune behavior without touching logic.
"""

# --- Model -------------------------------------------------------------------
# NON-NEGOTIABLE: legacy openai SDK (<1.0) + this exact model string.
# Defined once here and imported everywhere; never edit the value.
MODEL = "gpt-3.5-turbo"

# Generation knobs (mirror the original call_model signature).
GEN_MAX_TOKENS = 3000
GEN_TEMPERATURE = 0.7        # a little warmth so stories aren't flat
CLASSIFY_TEMPERATURE = 0.0   # we want stable, near-deterministic routing
CLASSIFY_MAX_TOKENS = 10
JUDGE_TEMPERATURE = 0.0      # consistent scoring run-to-run
JUDGE_MAX_TOKENS = 400

# --- Network resilience ------------------------------------------------------
# gpt-3.5-turbo intermittently returns 500s / times out. Fail a hung call fast,
# then retry transient errors with exponential backoff instead of crashing.
REQUEST_TIMEOUT = 45         # seconds per single API call
MAX_RETRIES = 3              # extra attempts after the first on transient errors
RETRY_BASE_DELAY = 2         # backoff base: waits 2s, 4s, 8s between retries

# --- Agent loop --------------------------------------------------------------
MAX_ITERATIONS = 3           # generate -> judge -> revise rounds before we stop

# --- Story length target (words) --------------------------------------------
MIN_WORDS = 400
MAX_WORDS = 600

# --- Categories --------------------------------------------------------------
CATEGORIES = ["adventure", "friendship", "calm_bedtime", "silly"]
DEFAULT_CATEGORY = "calm_bedtime"   # safe, soothing fallback for unknown input

# --- Judge rubric ------------------------------------------------------------
# Each dimension is scored 1-5 and must meet its threshold for the story to pass.
RUBRIC_DIMENSIONS = [
    "age_appropriateness",
    "arc_completeness",
    "vocabulary_level",
    "safety",
    "length",
]

THRESHOLDS = {
    "age_appropriateness": 4,
    "arc_completeness": 4,
    "vocabulary_level": 4,
    "safety": 5,    # safety is strict: anything less than perfect fails
    "length": 3,    # length is soft: close-enough is acceptable
}

# --- Input safety gate -------------------------------------------------------
# Layer 1: obvious terms blocked instantly with no API call. Matched on whole
# words (so "warm" / "reward" don't trip "war"). Layer 2 (an LLM gate) handles
# everything subtler. Tune this list here rather than in code.
BLOCKED_TERMS = [
    "sex", "sexual", "porn", "nude", "naked", "rape",
    "kill", "murder", "gun", "knife", "gore", "blood",
    "war", "drug", "cocaine", "suicide", "terrorist",
]

# Friendly, child-appropriate message shown when a request is blocked.
SAFETY_REDIRECT = (
    "I can only tell gentle, kid-friendly bedtime stories. Try something like a "
    "brave little animal, a friendship adventure, or a calm sleepy tale."
)

# --- Craft enforcement -------------------------------------------------------
# Sound words (onomatopoeia) make bedtime stories soothing to hear, but a weak
# model under-delivers on the prompt instruction. So we ALSO check for them in
# code: a draft with fewer than MIN_SOUND_WORDS spelled-out sounds fails and is
# sent back for revision. Detection = elongated runs ("Shhhh", "yawwwn") plus
# these plain onomatopoeia words (whole-word matched). Tune here.
MIN_SOUND_WORDS = 3
SOUND_WORDS = [
    "shh", "hush", "swish", "buzz", "hum", "yawn", "splash", "crunch", "munch",
    "drip", "patter", "rustle", "whoosh", "pop", "boing", "splat", "plop",
    "thump", "creak", "hiss", "chirp", "tweet", "ribbit", "quack", "moo", "baa",
    "woof", "meow", "purr", "snore", "giggle", "tick", "tock", "ding", "knock",
]
