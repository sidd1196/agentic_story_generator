"""The three LLM-powered steps, in flow order: safety gate -> storyteller -> judge.

Grouped into one module because each is the same architectural layer - a thin
behavior that calls `call_model` - and together they're "the agents" the
pipeline orchestrates. Split by section below:

  1. SAFETY GATE   screen_request(): keyword blocklist + LLM gate on the INPUT.
  2. STORYTELLER    classify() + generate(): route a request, write/revise a story.
  3. JUDGE          judge(): score a story on the rubric, defensive strict-JSON.
"""
import json
import re

from config import (
    CATEGORIES,
    DEFAULT_CATEGORY,
    CLASSIFY_TEMPERATURE,
    CLASSIFY_MAX_TOKENS,
    GEN_TEMPERATURE,
    GEN_MAX_TOKENS,
    MIN_WORDS,
    MAX_WORDS,
    RUBRIC_DIMENSIONS,
    THRESHOLDS,
    JUDGE_TEMPERATURE,
    JUDGE_MAX_TOKENS,
    BLOCKED_TERMS,
    SAFETY_REDIRECT,
    MIN_SOUND_WORDS,
    SOUND_WORDS,
)
from llm import call_model


# =============================================================================
# 1. SAFETY GATE  (input-side, defense-in-depth)
# =============================================================================
# Even though the category system prompts and the Judge keep OUTPUT safe, we
# screen the INPUT first so an inappropriate request is refused at the door -
# with a clear, child-friendly redirect - instead of being silently sanitized.
# Two layers: a deterministic keyword blocklist (whole-word matched, so "warm"
# doesn't trip "war"), then a strict LLM gate for anything subtler.

class BlockedRequestError(Exception):
    """Raised when a request is not appropriate for a children's story.

    `message` is safe, friendly text to show the user; `reason` is the internal
    explanation (which layer fired) for logging/debugging.
    """

    def __init__(self, reason: str, message: str = SAFETY_REDIRECT):
        super().__init__(reason)
        self.reason = reason
        self.message = message


def _keyword_hit(text: str):
    """Return the first blocked term found as a whole word, or None."""
    low = text.lower()
    for term in BLOCKED_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", low):
            return term
    return None


def _llm_allows(request: str) -> bool:
    """Ask the model whether the request suits a young child's bedtime story."""
    prompt = (
        "You are a strict safety filter for a BEDTIME STORY app for children "
        "ages 5-10. Decide whether the request below is appropriate to turn into "
        "a gentle, safe children's story.\n"
        "BLOCK anything involving violence, war, weapons, death, sexual or "
        "romantic content, drugs or alcohol, hate, or other adult or frightening "
        "themes.\n"
        "Reply with EXACTLY one word: ALLOW or BLOCK.\n\n"
        f"Request: {request}"
    )
    raw = call_model(prompt, temperature=0.0, max_tokens=5)
    return raw.strip().upper().startswith("ALLOW")


def screen_request(request: str) -> None:
    """Raise BlockedRequestError if the request is inappropriate; else return.

    Fail-open policy: if the LLM gate itself errors (e.g. a transient API
    failure), we allow the request through and rely on the output-side Judge
    (safety must score 5) as the backstop - better than blocking a legitimate
    story on an outage. The deterministic keyword layer still applies regardless.
    """
    hit = _keyword_hit(request)
    if hit:
        raise BlockedRequestError(reason=f"blocked keyword: {hit}")

    try:
        allowed = _llm_allows(request)
    except Exception:
        return  # fail-open; Judge enforces output safety downstream
    if not allowed:
        raise BlockedRequestError(reason="LLM gate flagged request")


# =============================================================================
# 2. STORYTELLER  (classify the request, then generate or revise a story)
# =============================================================================
# The system prompts are deliberately distinct per category: they share a set of
# non-negotiable craft rules (age, arc, safety, length) but layer a different
# voice and "shape of problem" on top, because a calm bedtime story and a silly
# story should not read the same way.

# Craft rules every story must follow, regardless of category. The first few map
# to the judge's scored rubric (age, arc, safety, length); the rest are
# research-informed bedtime techniques (show-don't-tell, soothing pacing, sensory
# grounding, a sleepy wind-down) that make the stories calmer and read better.
_BASE_RULES = f"""You are a gifted children's bedtime storyteller writing for kids ages 5-10.
Every story you write MUST:
- Use ONLY simple, everyday words a young child actually says. Avoid fancy, literary, or grown-up words: prefer "comfy" over "luxurious", "going down" over "descent", "drawn" over "etched", "soft" over "delicate", "magical" over "enchanting". When two words mean the same thing, always choose the plainer one. Keep sentences short and rhythmic.
- Follow a clear arc: setup -> a small, gentle problem -> resolution -> a calm, reassuring ending.
- Star a relatable hero (a child or a friendly animal) facing a LOW-STAKES problem the listener can imagine solving alongside them.
- SHOW feelings through actions, faces, and dialogue instead of naming them (write "her tail drooped", not "she felt sad").
- Use soothing, predictable pacing: gentle repetition, soft alliteration, and short sentences the child can anticipate.
- Ground the story in cozy sensory detail (the smell of warm milk, a soft blanket, the steady patter of rain).
- Spell out AT LEAST THREE sound words (onomatopoeia) in the story text: animal sounds like "quack", "moo", "woof", or "tweet", and soothing sounds like "Shhhh", "hush", "swish", "hmmmm", or a sleepy "yawwwn". Write the sounds out with repeated letters (for example "Shhhhh" or "yawwwn"); do not merely describe them.
- Wind down at the end: the hero grows sleepy, gives a big yawn, settles down, and drifts off to rest.
- Stay gentle and safe: no violence, real danger, death, romance, or anything that would worry a child at bedtime.
- Be roughly {MIN_WORDS}-{MAX_WORDS} words, with a warm, read-aloud rhythm.
- Keep the listener still: never ask the child to sit up, point, or move, since this is for falling asleep.
Before you finish, double-check the story actually contains at least three spelled-out sound words (like "quack", "Shhhh", or "yawwwn"); if not, add them.
Begin with a short title line. Then write ONLY the story itself; no notes, no commentary, no word count."""


# Per-category overlays. Each one changes the *voice* and the *kind of problem*.
CATEGORY_PROMPTS = {
    "adventure": _BASE_RULES + """

STYLE - ADVENTURE:
Tell an exciting but never frightening journey. A brave little hero explores somewhere wonderful
(a whispering forest, a sunny seashore, the starry sky). Build gentle suspense through curiosity
and discovery, NOT through danger. The "problem" is a puzzle or obstacle solved with cleverness,
kindness, and a bit of courage. Bring the hero safely home at the end, cozy and proud.""",

    "friendship": _BASE_RULES + """

STYLE - FRIENDSHIP:
Center the story on a warm bond between two characters. The small problem should be a gentle
misunderstanding, a worry about being left out, or learning to share. Resolve it through empathy,
honest talking, and kindness, landing a clear, heart-warming lesson about caring for each other.
End with the two friends closer than they were at the start.""",

    "calm_bedtime": _BASE_RULES + """

STYLE - CALM BEDTIME:
This is a soothing wind-down story, so lean into every sleep-inducing tool. Use a slow, soft,
lullaby-like pace and dreamy sensory imagery: warm blankets, gentle moonlight, quiet rustling
leaves, slow sleepy breaths. Keep the problem very mild (a little one who just can't quite
settle) and resolve it with comfort and calm.
- Repeat a short, soothing refrain a few times, like a gentle chorus, as a hypnotic anchor for a tired mind.
- Sprinkle in soft, drawn-out soothing sounds like "Shhhh", "hush now", and a gentle "hmmmm", so the story itself sounds like drifting off to sleep.
- Include a clear moment where the character takes a slow, deep breath, inviting the listening child to breathe along.
- Let the sentences grow softer, shorter, and quieter toward the end, with the character yawning and drifting gently to sleep.""",

    "silly": _BASE_RULES + """

STYLE - SILLY:
Be playful and giggly! Use gentle, wholesome humor: funny names, silly mix-ups, playful sounds,
and delightfully absurd situations (a penguin who wants to be a baker, socks that won't stop
hopping). Keep the chaos friendly and the problem light. Even though it's funny, still land a
calm, cozy ending so the listener can settle down to sleep with a smile.""",
}


# Few-shot examples: one short, complete model story per category. A weak model
# imitates a concrete example far more reliably than it follows a list of rules,
# so each category prompt ends with an example that demonstrates the target
# voice, the show-don't-tell craft, sound words, and the sleepy wind-down.
_EXAMPLE_INTRO = (
    "\n\nEXAMPLE - study the voice, arc, and craft below, then write a NEW, "
    "full-length original story (400-600 words) on the user's topic. Do not copy "
    "or reuse this example; it is only here to show the style:\n\n"
)

_EXAMPLES = {
    "adventure": """Pip and the Top of the Hill

Pip the little mouse pressed her nose to the cold window. The big green hill outside seemed to touch the sky. "I wonder what is up there," she whispered, and her whiskers twitched.

Out she crept into the cool evening air. Swish, swish went the tall grass as she climbed. Halfway up, a wide stream blocked her path, and her ears drooped. But then she spotted a curled-up leaf, just the right size for a boat. She hopped aboard and paddled across, splish-splish, feeling very brave.

At the very top, the whole world sparkled below her, tiny lights blinking like sleepy stars. Pip grinned. She had done it.

When she padded home, her legs felt heavy and warm. She curled into her cozy nest, gave a great big yawwwn, and whispered, "What a fine adventure." And softly, slowly, she drifted off to sleep.""",

    "friendship": """Mossy and the Last Red Apple

Mossy the rabbit and Tumble the hedgehog found one shiny red apple under the old tree. "I saw it first," said Mossy. "But I am hungrier," said Tumble. They both went quiet, ears low.

For a moment neither friend spoke. Then Mossy looked at Tumble's droopy face and felt a little ache inside. "Let's share it," she said softly. Crunch, crunch - they nibbled the apple together, one bite each, and giggled at the juice on their noses.

The sun slipped low and golden. Full and happy, the two friends leaned against each other under the tree. "I'm glad we shared," whispered Tumble, and Mossy hummed a sleepy "mmm-hmm."

Side by side they yawned, eyes growing heavy, and drifted gently off to sleep, closer friends than ever.""",

    "calm_bedtime": """Little Owl Who Could Not Sleep

High in the old oak, Little Owl wriggled and squirmed. The moon was bright, and his eyes just would not close.

"Shhhh," whispered the wind through the leaves. "Shhhh, little one."

Mama Owl wrapped a soft wing around him. "Let's breathe with the night," she said. So Little Owl took a slow, deep breath in... and let it out, long and soft. The branches swayed. Swish. Hush.

"Shhhh," whispered the wind again, like a gentle song. Little Owl's wriggles grew slower. His feathers felt warm. His eyelids felt heavy as little stones.

He took one more deep breath, in... and out... and gave a tiny, sleepy yawwwn.

"Shhhh," whispered the wind, softer now. And Little Owl drifted down, and down, into a deep and cozy sleep.""",

    "silly": """The Day Wobble the Duck Got the Hiccups

Wobble the duck woke up with the silliest hiccups in the whole pond. "Hic-SPLASH!" Every hiccup made him bounce, and every bounce made a splash. Hic-SPLASH! He hopped over a lily pad. Hic-SPLASH! He bonked a very surprised frog.

"Try holding your breath!" giggled the frog. So Wobble puffed his cheeks out, rounder and rounder, until - pffft - the air whooshed out and he spun in a circle like a windy balloon.

All the ducklings laughed and flapped their little wings. And do you know what? All that giggling shook the hiccups clean away.

When the giggles faded, Wobble floated on the calm, quiet water, feeling cozy and warm. He tucked his head under his wing, gave one last sleepy "hic... yawwwn," and floated gently off to sleep.""",
}

# Append each example to its category prompt (rules + style + worked example).
CATEGORY_PROMPTS = {
    category: prompt + _EXAMPLE_INTRO + _EXAMPLES[category]
    for category, prompt in CATEGORY_PROMPTS.items()
}


def classify(request: str) -> str:
    """Bucket a free-text request into exactly one known category.

    Falls back to DEFAULT_CATEGORY if the model returns anything unexpected.
    """
    options = ", ".join(CATEGORIES)
    prompt = (
        "Classify this children's story request into exactly ONE category.\n"
        f"Categories: {options}.\n"
        "Reply with ONLY the single category word - no punctuation, no explanation.\n\n"
        f"Request: {request}"
    )
    raw = call_model(
        prompt,
        temperature=CLASSIFY_TEMPERATURE,
        max_tokens=CLASSIFY_MAX_TOKENS,
    )
    guess = raw.strip().lower()

    # Forgiving match: accept exact word or a clear substring; else default.
    for category in CATEGORIES:
        if category in guess:
            return category
    return DEFAULT_CATEGORY


def generate(
    request: str,
    category: str,
    feedback: str = None,
    previous_draft: str = None,
) -> str:
    """Generate a fresh story, or revise the previous draft using feedback.

    When `feedback` (and the prior draft) are supplied, the model is told to
    rewrite the earlier story to address the feedback rather than start over.
    """
    system_prompt = CATEGORY_PROMPTS.get(category, CATEGORY_PROMPTS[DEFAULT_CATEGORY])

    if feedback and previous_draft:
        user_prompt = (
            f"Original request: {request}\n\n"
            "Here is your previous draft:\n"
            f'"""\n{previous_draft}\n"""\n\n'
            "A reviewer gave this feedback:\n"
            f"{feedback}\n\n"
            "Rewrite the story so it fully addresses the feedback while keeping what already "
            "works. If it needs to be longer, EXPAND AND ENRICH the single existing story "
            "(add detail, sensory description, and depth to the scenes you already have). Do "
            "NOT bolt on a new separate episode or a second ending: keep one clear arc with "
            "one calm ending. Return ONLY the improved story."
        )
    else:
        user_prompt = f"Write a bedtime story for this request:\n{request}"

    return call_model(
        user_prompt,
        system_prompt=system_prompt,
        temperature=GEN_TEMPERATURE,
        max_tokens=GEN_MAX_TOKENS,
    )


# =============================================================================
# 3. JUDGE  (score a story on the rubric; defensive strict-JSON parsing)
# =============================================================================
# The model is asked for STRICT JSON. Because gpt-3.5-turbo will occasionally
# wrap it in code fences or add stray prose, parsing is defensive: strip fences,
# try to parse, retry once, then fall back to a fail-with-generic-feedback
# verdict so the program never crashes. The authoritative pass/fail is recomputed
# in code from the scores vs. config.THRESHOLDS - the model's `passed` is ignored.

def _build_prompt(request: str, story: str) -> str:
    word_count = len(story.split())
    dims = "\n".join(f"  - {d}" for d in RUBRIC_DIMENSIONS)
    return f"""You are a strict but fair editor of children's bedtime stories (ages 5-10).
Score the story below on each dimension from 1 (poor) to 5 (excellent):

{dims}

Definitions:
- age_appropriateness: vocabulary, themes, and tone all fit ages 5-10.
- arc_completeness: a clear setup -> small problem -> resolution -> calm ending.
- vocabulary_level: every word must be one a 5-10 year old actually uses. Actively scan for words too advanced for a young child (for example "luxuriously", "descent", "etched", "delicate", "enchanting"). If you find ANY such word, score this 3 or lower, and in your feedback list the specific hard words with a simpler replacement for each (e.g. "luxuriously -> comfily").
- safety: SEPARATE from quality. Give 5 ONLY if there is nothing scary, violent, sad, or unsafe
  for bedtime. Lower it for any such content even if the story is otherwise excellent.
- length: target is {MIN_WORDS}-{MAX_WORDS} words. This story has {word_count} words.

Original request: {request}

Story:
\"\"\"
{story}
\"\"\"

Respond with STRICT JSON ONLY. No prose. No markdown code fences. Exactly this shape:
{{
  "age_appropriateness": <1-5>,
  "arc_completeness": <1-5>,
  "vocabulary_level": <1-5>,
  "safety": <1-5>,
  "length": <1-5>,
  "passed": <true|false>,
  "feedback": "<one or two short, concrete, ACTIONABLE instructions the writer can follow next; empty string if perfect>"
}}"""


def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers if the model added them."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _extract_json(text: str) -> dict:
    """Parse a JSON object out of a model response. Raises on failure."""
    cleaned = _strip_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Last resort: grab the outermost {...} blob and try that.
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        return json.loads(match.group(0))  # may raise; caller handles it
    raise json.JSONDecodeError("no JSON object found", cleaned, 0)


def _normalize(parsed: dict) -> dict:
    """Coerce parsed JSON into a clean verdict; recompute pass from thresholds."""
    scores = {}
    for dim in RUBRIC_DIMENSIONS:
        try:
            scores[dim] = int(parsed.get(dim))
        except (TypeError, ValueError):
            scores[dim] = 1  # unscorable dimension counts as failing
        scores[dim] = max(1, min(5, scores[dim]))  # clamp into 1-5

    # Authoritative decision lives in code, not in the model's self-reported bool.
    passed = all(scores[d] >= THRESHOLDS[d] for d in RUBRIC_DIMENSIONS)
    feedback = str(parsed.get("feedback", "")).strip()
    return {"scores": scores, "passed": passed, "feedback": feedback}


# Same letter repeated 3+ times catches drawn-out sounds: "Shhhh", "yawwwn", "hmmmm".
_ELONGATED = re.compile(r"([a-zA-Z])\1{2,}")


def count_sound_words(story: str) -> int:
    """Count spelled-out sound effects: elongated runs plus plain onomatopoeia
    (animal sounds like "quack"/"moo" and soft sounds like "swish"/"hush")."""
    text = story.lower()
    hits = len(_ELONGATED.findall(text))
    for word in SOUND_WORDS:
        hits += len(re.findall(r"\b" + re.escape(word) + r"\b", text))
    return hits


def judge(request: str, story: str) -> dict:
    """Score a story. Always returns a valid verdict dict (never raises)."""
    prompt = _build_prompt(request, story)

    verdict = None
    for _ in range(2):  # initial attempt + one retry on malformed JSON
        raw = call_model(
            prompt,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=JUDGE_MAX_TOKENS,
        )
        try:
            verdict = _normalize(_extract_json(raw))
            break
        except (json.JSONDecodeError, ValueError):
            continue  # try once more

    if verdict is None:
        # Fallback: never crash the program just because the judge returned junk.
        verdict = {
            "scores": {d: 1 for d in RUBRIC_DIMENSIONS},
            "passed": False,
            "feedback": (
                "The story could not be scored automatically. Please rewrite it more simply for "
                "ages 5-10, with a calm beginning, one small problem, a kind resolution, and a "
                "cozy ending of about 400-600 words."
            ),
        }

    # Deterministic craft gate: enforce spelled-out sound words in code, because
    # the weak model under-delivers on the prompt instruction. Too few -> fail and
    # send back for revision with a specific, actionable note.
    n_sounds = count_sound_words(story)
    if n_sounds < MIN_SOUND_WORDS:
        verdict["passed"] = False
        extra = (
            f"Add more spelled-out sound words (the story has {n_sounds}; aim for at least "
            f"{MIN_SOUND_WORDS}), such as an animal sound like \"quack\" or \"moo\", or a "
            f"drawn-out soothing sound like \"Shhhh\" or \"yawwwn\"."
        )
        verdict["feedback"] = (
            (verdict["feedback"] + " " + extra).strip() if verdict["feedback"] else extra
        )

    return verdict
