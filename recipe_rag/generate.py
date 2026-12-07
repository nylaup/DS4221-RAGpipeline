"""Generation: question + retrieved chunks -> cited answer.

Talks to any OpenAI-compatible chat endpoint, set by environment variables
(same names as Lab 10):

    LLM_BASE_URL   course endpoint, or http://localhost:11434/v1 for Ollama
    LLM_API_KEY    (any string for Ollama)
    LLM_MODEL      e.g. the course's Gemma 4 E4B id, or gemma4:e4b in Ollama

With no LLM_BASE_URL it runs in echo mode and returns the prompt, so the
retrieval half of the pipeline works offline.

Excerpts are numbered [1]..[k] in the prompt and the model cites those
numbers. (With full chunk ids, a 3B model invents them: it read step "4." in
Bourbon Apples and cited section:4 when the chunk was section:1, and it copied
the example id from the instructions.) parse_citations() maps the numbers back
to chunk ids, keeps only ones that were in the prompt, and the CLI joins them
to recipes.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

SYSTEM = ("You are a cooking assistant. Answer ONLY from the recipe excerpts provided. "
          "After every claim, cite the number of the excerpt it comes from in square brackets, "
          "e.g. [2]. If the excerpts do not contain the answer, "
          "say you could not find it in the cookbook. Be concise.")


def build_prompt(question: str, chunks: list[dict]) -> str:
    blocks = [f"[{i}] (recipe: {c['title']})\n{c['text']}" for i, c in enumerate(chunks, 1)]
    return ("Recipe excerpts:\n\n" + "\n\n---\n\n".join(blocks)
            + f"\n\nQuestion: {question}\nAnswer with citations:")


def llm_configured() -> bool:
    return bool(os.environ.get("LLM_BASE_URL"))


def chat(messages: list[dict], temperature: float = 0.0, timeout: int = 120) -> str:
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    req = urllib.request.Request(
        base + "/chat/completions",
        headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', 'none')}",
                 "Content-Type": "application/json"},
        data=json.dumps({"model": os.environ.get("LLM_MODEL", ""), "messages": messages,
                         "temperature": temperature}).encode())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def generate(question: str, chunks: list[dict]) -> str:
    prompt = build_prompt(question, chunks)
    if not llm_configured():
        return "[echo mode: set LLM_BASE_URL / LLM_API_KEY / LLM_MODEL for a real answer]\n\n" + prompt
    return chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])


def parse_citations(answer: str, chunks: list[dict]) -> list[str]:
    """Chunk ids cited in the answer: excerpt numbers [2], [1, 3] (or a full
    chunk id), kept only if they were in the prompt, in order of first use."""
    valid = {c["chunk_id"] for c in chunks}
    seen = []
    for cid in re.findall(r"\[([^\[\]]+)\]", answer):
        for part in re.split(r"[,;]\s*", cid):
            part = part.strip()
            if part.isdigit() and 1 <= int(part) <= len(chunks):
                part = chunks[int(part) - 1]["chunk_id"]
            if part in valid and part not in seen:
                seen.append(part)
    return seen
