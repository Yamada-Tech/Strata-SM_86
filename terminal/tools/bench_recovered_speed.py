# Quick benchmark of the recovered local model (owner's request, 2026-12-10): prefill + decode tok/s.
# Run: python terminal/tools/bench_recovered_speed.py   (the server must answer on URL below)
# The server answers non-stream with a `timings` block (prompt_per_second / predicted_per_second), so this
# reads that directly - same numbers the app's own bench uses.
import json, time, urllib.request

URL = "http://127.0.0.1:11072/v1/chat/completions"
KEY = "dummy"
MODEL = "qwen4-35b-a3b-thebi11iona1re-qwen4-35b-a3b-obliterated-looped-q4_k_m-gguf"

PROMPTS = [
    "Explain in detail how a transformer decoder block works: attention, residual connections, normalization, and the feed-forward network. Cover the shapes of the tensors and why each piece exists.",
    "Write a detailed guide about the differences between CUDA, HIP and SYCL as GPU programming models, including memory models, kernel launch and compilation toolchains.",
    "Describe the architecture of a mixture-of-experts language model in detail: routers, expert parallelism, token dispatch, and why the active parameter count stays small.",
]

def chat(prompt: str, max_tokens: int) -> dict:
    body = {"model": MODEL, "stream": False, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    t1 = time.monotonic()
    u = d.get("usage") or {}
    tm = d.get("timings") or {}
    print(f"  prompt {u.get('prompt_tokens', 0)} tok -> {tm.get('prompt_per_second', 0):.1f} tok/s prefill; "
          f"{u.get('completion_tokens', 0)} tok -> {tm.get('predicted_per_second', 0):.1f} tok/s decode "
          f"(wall {t1 - t0:.1f}s)")
    return tm

for i, p in enumerate(PROMPTS, 1):
    print(f"prompt {i}:")
    chat(p, 512)

print("long prompt (2k+ tokens, cache miss):")
long_p = PROMPTS[0] * 12
chat(long_p, 128)