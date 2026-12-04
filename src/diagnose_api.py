# Checks the model IDs and whether each model actually reasons.

import os
import sys
import time

import openai

import selfplay

BASE_URL = "https://chat-api.tamu.ai/api"
PROMPT = ("How many positive integers below 1000 are divisible by 3 or by 5, "
          "but not by 15? Answer with just the number.")


def error_text(e):
  status = getattr(e, "status_code", "")
  body = ""
  resp = getattr(e, "response", None)
  if resp is not None:
    try:
      body = resp.text.strip()
    except Exception:  # pylint: disable=broad-except
      body = ""
  return f"{type(e).__name__} {status}: {(body or str(e))[:500]}"


def streamed(client, model, effort):
  # One streamed request; returns (answer, reasoning tokens, seconds).
  kw = {"reasoning_effort": effort} if effort else {}
  msgs = [{"role": "user", "content": PROMPT}]
  t0 = time.time()
  try:  # ask the server to append token usage to the stream
    stream = client.chat.completions.create(
        model=model, messages=msgs, stream=True,
        stream_options={"include_usage": True}, **kw)
  except openai.BadRequestError:  # server may not accept stream_options
    stream = client.chat.completions.create(
        model=model, messages=msgs, stream=True, **kw)
  text, rt = "", "not reported"
  for chunk in stream:
    usage = getattr(chunk, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    if getattr(details, "reasoning_tokens", None) is not None:
      rt = str(details.reasoning_tokens)
    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
      text += chunk.choices[0].delta.content
  return text.strip(), rt, time.time() - t0


def main():
  client = getattr(selfplay, "client", None)
  if client is None:
    key = os.environ.get("TAMU_API_KEY")
    if not key:
      sys.exit("No `client` in selfplay.py and no TAMU_API_KEY set.")
    client = openai.OpenAI(base_url=BASE_URL, api_key=key)
  print(f"server: {client.base_url}\n")

  try:
    ids = sorted(m.id for m in client.models.list())
    print(f"{len(ids)} models available to this key")
    for m in selfplay.API_MODELS:
      print(f"  {m:<24} {'found' if m in ids else 'NOT FOUND'}")
    print()
  except Exception as e:  # pylint: disable=broad-except
    print(f"could not list models: {error_text(e)}\n")

  for m in selfplay.API_MODELS:
    for label, effort in [("default", None), ("effort=medium", "medium")]:
      try:
        text, rt, secs = streamed(client, m, effort)
        print(f"{m:<24} {label:<14} OK  {secs:5.1f}s  answer {text!r:.12}  "
              f"reasoning tokens: {rt}")
      except Exception as e:  # pylint: disable=broad-except
        print(f"{m:<24} {label:<14} FAILED  {error_text(e)}")


if __name__ == "__main__":
  main()
