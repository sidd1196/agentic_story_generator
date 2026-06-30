"""Thin wrapper around the OpenAI *legacy* SDK (openai<1.0).

`call_model` is preserved from the original skeleton: same legacy
`openai.ChatCompletion.create` call, same `gpt-3.5-turbo` model, same
`resp.choices[0].message["content"]` access pattern.

The ONLY addition is an optional `system_prompt` argument. When it is left as
None the request is a single user message - byte-for-byte identical to the
original behavior. Callers (storyteller, judge) pass a system prompt to steer
tone and format without changing the model or the SDK.
"""
import os
import time

import openai

from config import MODEL, REQUEST_TIMEOUT, MAX_RETRIES, RETRY_BASE_DELAY

# Transient errors worth retrying: server 500s, overload, timeouts, dropped
# connections, and rate limits. A bad request / auth error is NOT here - those
# won't fix themselves, so we let them raise immediately.
_RETRYABLE = (
    openai.error.APIError,
    openai.error.Timeout,
    openai.error.APIConnectionError,
    openai.error.ServiceUnavailableError,
    openai.error.RateLimitError,
)


def call_model(
    prompt: str,
    system_prompt: str = None,
    max_tokens: int = 3000,
    temperature: float = 0.1,
) -> str:
    openai.api_key = os.getenv("OPENAI_API_KEY")  # please use your own openai api key here.

    # Default (system_prompt is None) == the original: one user message only.
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = openai.ChatCompletion.create(
                model=MODEL,
                messages=messages,
                stream=False,
                max_tokens=max_tokens,
                temperature=temperature,
                request_timeout=REQUEST_TIMEOUT,  # don't let one call hang ~90s
            )
            return resp.choices[0].message["content"]  # type: ignore
        except _RETRYABLE as e:
            last_error = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * (2 ** attempt))  # 2s, 4s, 8s
                continue
            raise  # out of retries - surface the error to the caller
    raise last_error  # unreachable, but keeps intent explicit
