"""Local vision-language model: Qwen3.5-2B, the only VLM in v3.

Two ways to run it (VLM_RUNTIME):
  ollama        (default) Ollama's local server with the 8-bit build qwen3.5:2b-q8_0.
                Lighter and faster on a CPU than 16-bit, with almost no accuracy loss.
  transformers  the Hugging Face model in 16-bit (~4.5 GB RAM), loaded inside this process.
Thinking mode is off and decoding is greedy (temperature 0), so answers are short and repeatable.
"""
import base64
import io
import json
import re
import threading
import urllib.error
import urllib.request

import torch
from PIL import Image

from . import config

_lock = threading.Lock()
_model = _proc = None
IMAGE_SIDE = int(__import__("os").environ.get("LOCAL_VLM_IMAGE_SIDE", 512))   # smaller = faster on CPU


def _b64(p):
    buf = io.BytesIO()
    _img(p).save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def ollama_generate(system, user_text, images=(), max_tokens=300):
    """One chat call to the local Ollama server -> reply text."""
    body = {"model": config.OLLAMA_MODEL, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user_text, "images": [_b64(p) for p in images]}]}
    req = urllib.request.Request(config.OLLAMA_URL.rstrip("/") + "/api/chat", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama HTTP {e.code}: {e.read().decode(errors='replace')[:200]}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama not reachable at {config.OLLAMA_URL} (is it running?): {e}")
    return (out.get("message") or {}).get("content", "")


def load():
    """Load the model (transformers runtime) or check that Ollama has it (ollama runtime)."""
    if config.VLM_RUNTIME == "ollama":
        with urllib.request.urlopen(config.OLLAMA_URL.rstrip("/") + "/api/tags", timeout=10) as r:
            names = [m["name"] for m in json.loads(r.read()).get("models", [])]
        if config.OLLAMA_MODEL not in names:
            raise RuntimeError(f"run: ollama pull {config.OLLAMA_MODEL}")
        return None, None
    global _model, _proc
    with _lock:
        if _model is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            cuda = torch.cuda.is_available()
            dtype = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.bfloat16
            _proc = AutoProcessor.from_pretrained(config.LOCAL_VLM_MODEL)
            _model = AutoModelForImageTextToText.from_pretrained(
                config.LOCAL_VLM_MODEL, dtype=dtype, device_map="auto" if cuda else None).eval()
    return _model, _proc


def _img(p):
    im = p.convert("RGB") if isinstance(p, Image.Image) else Image.open(p).convert("RGB")
    im.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return im


@torch.no_grad()
def generate(system, user_text, images=(), max_tokens=300):
    model, proc = load()
    content = [{"type": "image", "image": _img(p)} for p in images] + [{"type": "text", "text": user_text}]
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]
    inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt", enable_thinking=False).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def call(system, user_text, images=(), max_tokens=300):
    """-> parsed JSON dict. Raises ValueError when the reply has no valid JSON."""
    if config.VLM_RUNTIME == "ollama":
        text = ollama_generate(system, user_text, images, max_tokens)
    else:
        text = generate(system, user_text, images, max_tokens)
    text = text.split("</think>")[-1]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]!r}")
    return json.loads(m.group(0))
