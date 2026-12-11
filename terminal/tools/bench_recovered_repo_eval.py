# Repo-understanding + fix-request accuracy eval for the recovered local model (owner's request, 2026-12-10).
# The terminal on this PC is cp932; force UTF-8 stdout so the model's own unicode (em dashes, arrows) prints.
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
# Two parts, both scored programmatically:
#   A) Understanding: questions over short excerpts of THIS repo (the kind of context VS Code hands an agent).
#      Scored by a keyword rubric: each required fact the answer contains scores 1.
#   B) Fix requests: small, self-contained coding tasks with a verifiable behaviour; the model's code is
#      exec'd and checked against assertions (applies-clean + passes = correct).
# Run: python terminal/tools/bench_recovered_repo_eval.py
import json, time, urllib.request

URL = "http://127.0.0.1:11072/v1/chat/completions"
KEY = "dummy"
MODEL = "qwen4-35b-a3b-thebi11iona1re-qwen4-35b-a3b-obliterated-looped-q4_k_m-gguf"


def ask(prompt: str, max_tokens: int = 700) -> str:
    body = {"model": MODEL, "stream": False, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    m = d["choices"][0]["message"]
    return (m.get("content") or "") + ("\n" + m.get("reasoning_content", "") if m.get("reasoning_content") else "")


# ---------------------------------------------------------------- part A: understanding (rubric = required facts)
UNDERSTANDING = [
    {
        "q": """You are working in a repository. This is the docstring and argparse block of terminal/tools/qwen4_split_gguf.py:

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-from", default=None, help="another file of the same repository that holds the model metadata")
    ap.add_argument("--also", action="append", default=[], help="another file of the same repository that holds tensors too")
```

Question: what are the two REQUIRED command-line arguments of this tool, and what does the tool write?""",
        "facts": ["--gguf", "--out"],
    },
    {
        "q": """This is from terminal/setup.py:

```python
def home() -> Path:
    \"\"\"Where an install writes (see above). A function, not a constant, so ROOT stays the one thing a caller can point elsewhere.\"\"\"
    return _CONTROL_HOME or ROOT
```

Question: what does home() return when _CONTROL_HOME is not set, and why is home() a function rather than a constant?""",
        "facts": ["ROOT", "function", "ROOT"],
    },
    {
        "q": """This is the engine build command documented in the repository README:

```
cmake -S engine -B engine/build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build engine/build-q4 --target strata -j
```

Question: which CMake flag selects the model geometry, what value does this checkout use, and which GPU architecture is targeted?""",
        "facts": ["STRATA_GEOMETRY", "q4_lite", "86"],
    },
    {
        "q": """From terminal/setup.py, the external-repository listing helper:

```python
def qwen4_ext_listing(...):
    ...
    for name, (size, url) in shards[want].items():
        low = name.lower()
        if low.endswith(".gguf") and "-00001-of-" in low:
            chosen["shard1"] = (name, size, url)
        elif low.endswith(".gguf") and "-00002-of-" in low:
            chosen["shard2"] = (name, size, url)
```

Question: how does this code decide which downloaded file plays the role of shard 1 and shard 2?""",
        "facts": ["-00001-of-", "-00002-of-"],
    },
    {
        "q": """The repository's AGENTS.md says:

- Before a merge run the whole check, not the folder you changed: `python tools/check`
- A new feature is opt-in, and the default path stays byte-identical to the last release.
- Change a default only where you measured it faster, and show the numbers.

Question: before merging a change, what must you run, and what two rules apply to new features and default changes?""",
        "facts": ["tools/check", "opt-in", "measured"],
    },
    {
        "q": """From terminal/setup.py:

```python
def qwen4_trunk_has_tensors(path: Path) -> bool:
    try:
        ...
        return len(gguf_lib().GGUFReader(str(path)).tensors) > 0
    except Exception:
        return True
```

Question: what does this function check, and what does it return when the file Cannot be read - and why that choice?""",
        "facts": ["tensors", "True", "unreadable"],
    },
]

# ---------------------------------------------------------------- part B: fix requests (verifiable behaviour)
FIX_TASKS = [
    {
        "q": """Write ONE Python function named `trunk_block_count(meta: dict) -> int`.
It takes a qwen4exp GGUF metadata dict (keys like "qwen4exp.block_count", "qwen4exp.nextn_predict_layers")
and returns block_count minus nextn_predict_layers (nextn_predict_layers defaults to 0 when missing).
Raise KeyError if "qwen4exp.block_count" is missing. No imports, no print, just the function definition.""",
        "check": """
def trunk_block_count(meta):
    bc = meta["qwen4exp.block_count"]
    return bc - int(meta.get("qwen4exp.nextn_predict_layers", 0) or 0)

assert trunk_block_count({"qwen4exp.block_count": 40, "qwen4exp.nextn_predict_layers": 1}) == 39
assert trunk_block_count({"qwen4exp.block_count": 40}) == 40
assert trunk_block_count({"qwen4exp.block_count": 48, "qwen4exp.nextn_predict_layers": 8}) == 40
try:
    trunk_block_count({})
    raise AssertionError("expected KeyError")
except KeyError:
    pass
""",
    },
    {
        "q": """Write ONE Python function named `shard_index(name: str) -> int | None`.
GGUF shard file names look like "Model-Q4_K_M-00002-of-00003.gguf": the shard number is the 5-digit group
after the last dash and before "-of-". Return that number as an int (so 2 above), or None when the name has
no such pattern (e.g. "mmproj-Q8_0.gguf" or "mtp-Qwen4-35B-A3B-Q4_0.gguf"). Use only the re module.
No print, just the function definition and its import.""",
        "check": """
import re
def shard_index(name):
    m = re.search(r"-(\\d{5})-of-", name)
    return int(m.group(1)) if m else None

assert shard_index("Qwen4-35B-A3B-OBLITERATED-Q4_K_M-00002-of-00003.gguf") == 2
assert shard_index("Qwen4-35B-A3B-OBLITERATED-Q4_K_M-00003-of-00003.gguf") == 3
assert shard_index("mmproj-Qwen4-35B-A3B-Q8_0.gguf") is None
assert shard_index("mtp-Qwen4-35B-A3B-Q4_0.gguf") is None
""",
    },
]


def extract_code(text: str) -> str:
    """Pull the first fenced python block, else the whole text."""
    import re
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def main() -> None:
    print("=== Part A: repo understanding (rubric) ===")
    a_total = a_got = 0
    for i, item in enumerate(UNDERSTANDING, 1):
        t0 = time.monotonic()
        ans = ask(item["q"])
        low = ans.lower()
        hits = sum(1 for f in item["facts"] if f.lower() in low)
        a_total += len(item["facts"])
        a_got += hits
        print(f"Q{i}: {hits}/{len(item['facts'])} facts ({time.monotonic() - t0:.1f}s) | answer head: {ans[:120]!r}")

    print("=== Part B: fix requests (verifiable) ===")
    b_ok = 0
    for i, task in enumerate(FIX_TASKS, 1):
        t0 = time.monotonic()
        ans = ask(task["q"])
        code = extract_code(ans)
        ns: dict = {}
        try:
            exec(code, ns)
            exec(task["check"], ns)
            ok = True
        except Exception as e:  # noqa: BLE001
            ok = False
            err = f"{type(e).__name__}: {e}"
        b_ok += ok
        print(f"Task {i}: {'PASS' if ok else 'FAIL ' + err} ({time.monotonic() - t0:.1f}s)")

    print(f"=== Accuracy: understanding {a_got}/{a_total} = {100 * a_got / a_total:.0f}% | fixes {b_ok}/{len(FIX_TASKS)} = {100 * b_ok / len(FIX_TASKS):.0f}% ===")


if __name__ == "__main__":
    main()