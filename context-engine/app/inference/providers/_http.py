"""HTTP helpers shared by the provider implementations."""

import httpx


def raise_with_detail(response: httpx.Response) -> None:
    """raise_for_status(), keeping the server's error body in the message.

    The bare status ("400 Bad Request") hid the cause; the body says, e.g.,
    "request (4435 tokens) exceeds the available context size (4096 tokens)",
    which the inference service uses to shrink the prompt and retry. Handles
    Ollama's {"error": "..."} and OpenAI's {"error": {"message": "..."}}.
    """
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        try:
            error = response.json().get("error")
            detail = error.get("message") if isinstance(error, dict) else error
        except Exception:
            detail = None
        raise httpx.HTTPStatusError(
            f"{exc} — {detail or response.text}"[:800],
            request=exc.request,
            response=exc.response,
        ) from exc
