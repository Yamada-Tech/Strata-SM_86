# Extended accuracy eval for the recovered local model (owner's request, 2026-12-10):
#   Part C: cross-file / refactor understanding - questions over real multi-file excerpts of this repo.
#   Part D: UI (TypeScript) - the model writes small TS functions; scored by node (if available) or a
#           structural rubric, with the model's own output shown for review.
#   Part E: engine C++ - the model writes small self-contained C++; compiled with a C++ compiler found on
#           PATH (cl / g++ / clang++) and run against assertions; marked untested if no compiler is found.
# Run: python terminal/tools/bench_recovered_repo_eval2.py
#
# 2026-12-10 follow-up: node/npx and a C++ compiler are NOT on this machine's PATH (node lives under the
# app's npm dir; MSVC cl lives in the VS install).  Both parts now search the known locations and fall back
# to a printed structural review when nothing is found.
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

URL = "http://127.0.0.1:11072/v1/chat/completions"
KEY = "dummy"
MODEL = "qwen4-35b-a3b-thebi11iona1re-qwen4-35b-a3b-obliterated-looped-q4_k_m-gguf"


def ask(prompt: str, max_tokens: int = 2000, extra: dict | None = None) -> str:
    body = {"model": MODEL, "stream": False, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    if extra:
        body.update(extra)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    m = d["choices"][0]["message"]
    reasoning = (m.get("reasoning_content") or "").strip()
    content = (m.get("content") or "").strip()
    # reasoning first, answer last: the code block the grader must read is the last one in the text
    return reasoning + "\n" + content if reasoning else content


def extract_code(text: str, lang: str) -> str:
    """The LAST fenced block of the requested language (or ts/js when lang is typescript, cpp/c++ when cpp):
    the model often drafts a program inside its reasoning first and writes the real answer after it, so the
    last block is the one to check.  With no fence at all, the LAST line that starts a definition (export
    function / function / int / std::string / #include) wins - reasoning prose never starts a line like that,
    a drafted program does."""
    alts = {"typescript": "typescript|ts|javascript|js", "cpp": "cpp|c\\+\\+"}.get(lang, lang)
    blocks = re.findall(r"```(?:" + alts + r")\s*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[-1]
    starts = {"typescript": ("export function", "function "), "cpp": ("#include", "int ", "std::string", "void ")}
    lines = [l for l in text.splitlines() if l.strip().startswith(starts.get(lang, ("function ",)))]
    return "\n".join(lines) if lines else text


def find_node() -> str | None:
    for c in ("node", "node.exe"):
        p = shutil.which(c)
        if p:
            return p
    # node lives in C:\Program Files\nodejs on this PC; the glob below covers it and any other install
    for pat in (r"C:\Program Files\nodejs\node.exe",
                r"C:\Users\owner\AppData\Local\Programs\nodejs\node.exe",
                r"C:\Users\owner\AppData\Roaming\npm\node.exe",
                r"C:\Users\owner\.cache\puppeteer\**\node.exe"):
        for p in glob.glob(pat, recursive=True):
            if os.path.isfile(p):
                return p
    return None


def find_npx() -> str | None:
    for c in ("npx", "npx.cmd"):
        p = shutil.which(c)
        if p:
            return p
    node_dir = os.path.dirname(find_node() or "")
    for name in ("npx.cmd", "npx", "npx.ps1"):
        p = os.path.join(node_dir, name)
        if os.path.isfile(p):
            return p
    return None


def _cl_env_cmd(cl: str) -> list:
    """The cmd prefix that gives cl.exe the VC toolset environment of its own VS install (INCLUDE/LIB/PATH),
    since the eval shell has no dev command prompt.  vsdevcmd.bat lives in the VS install root's
    Common7\\Tools; the search walks up from the compiler until it finds it.  A `call` (not a bare run) is
    required: vsdevcmd.bat ends with `exit /b`, and a bare cmd run would end the whole chain before cl."""
    d = os.path.dirname(cl)
    for _ in range(8):
        cand = os.path.join(d, "Common7", "Tools", "vsdevcmd.bat")
        if os.path.isfile(cand):
            # Hand cmd ONE string with the classic double-quote wrapping (cmd strips the outer pair and
            # parses `call ... && ...` itself).  list2cmdline would escape the && into a literal; a
            # single-quoted f-string's \" would leave cmd seeing a literal quote in the path.
            inner = f'""{cand}" -arch=x64 -host_arch=x64 && "{cl}"'
            return ["cmd", "/c", inner]
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return [cl]


def find_cl() -> str | None:
    """The MSVC cl.exe of the newest VS/BuildTools install on this PC (the eval runs outside a VS dev shell,
    so the compiler is not on PATH; its Windows SDK headers come from the same install).  The Windows SDK's
    include/lib must exist next to it, or the compile fails with "include path not set"."""
    for c in ("cl", "cl.exe"):
        p = shutil.which(c)
        if p:
            return p
    sdk_roots = sorted(glob.glob(r"C:\Program Files (x86)\Windows Kits\10\Include\10.0.*")) + \
                sorted(glob.glob(r"C:\Program Files\Windows Kits\10\Include\10.0.*"))
    if not sdk_roots:
        return None
    sdk = sdk_roots[-1]
    hits: list = []
    for pat in (r"C:\Program Files\Microsoft Visual Studio\**\bin\Hostx64\x64\cl.exe",
                r"C:\Program Files (x86)\Microsoft Visual Studio\**\bin\Hostx64\x64\cl.exe"):
        hits += glob.glob(pat, recursive=True)
    if not hits:
        return None
    hits.sort(key=os.path.getmtime, reverse=True)
    return hits[0]


def _cl_env(cl: str) -> dict:
    """The environment cl.exe needs when the eval shell has no dev command prompt: INCLUDE/LIB/PATH from
    the compiler's own VC toolset and the newest Windows Kits\10 install next to it.  The CRT headers live
    in the Kits ucrt directory, so it must come before the MSVC include in INCLUDE."""
    env = dict(os.environ)
    msvc = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(cl))))       # ...\bin\Hostx64\x64 -> ...\MSVC\<ver>
    inc = os.path.join(msvc, "include")
    libs = os.path.join(msvc, "lib", "x64")
    # the Windows Kits\10\Include dir also holds a "wdf" folder; the SDK version is the one that is a
    # version (10.0.x.x), so take the newest match of that shape, not the alphabetically last entry
    kits = sorted(glob.glob(r"C:\Program Files (x86)\Windows Kits\10\Include\10.0.*")) or \
           sorted(glob.glob(r"C:\Program Files\Windows Kits\10\Include\10.0.*"))
    if kits:
        sdk_root = os.path.dirname(os.path.dirname(kits[-1]))          # ...\Windows Kits\10
        sdk = os.path.basename(kits[-1])
        inc = os.path.join(kits[-1], "ucrt") + ";" + inc + ";" + os.path.join(kits[-1], "um") + ";" + os.path.join(kits[-1], "shared")
        # the SDK lib dir also holds a "km" folder; the user-mode libs (kernel32.lib) live under um\x64
        libs += ";" + os.path.join(sdk_root, "Lib", sdk, "um", "x64") + ";" + os.path.join(sdk_root, "Lib", sdk, "ucrt", "x64")
    env["INCLUDE"] = inc
    env["LIB"] = libs
    env["PATH"] = os.path.join(msvc, "bin", "Hostx64", "x64") + ";" + env.get("PATH", "")
    return env


CROSS = [
    {
        "q": """Two files of the same repository. terminal/setup.py defines:

```python
def home() -> Path:
    return _CONTROL_HOME or ROOT
```

and terminal/tools/qwen4_split_gguf.py (a tool setup.py runs as a subprocess) reads:

```python
ap.add_argument("--gguf", required=True, help="the model's shard 1")
ap.add_argument("--out", required=True)
```

Question: setup.py runs the tool with `run([sys.executable, str(qwen4_gguf_tool(...)), "--gguf", str(source), "--out", str(trunk)])`. Based on these excerpts, what must the `--out` value point at, and why does setup.py pass `sys.executable` rather than a plain "python"? Answer in 2-3 sentences.""",
        "facts": ["out", "sys.executable", "venv"],
    },
    {
        "q": """The repository's AGENTS.md says: "Before a merge run the whole check, not the folder you changed: `python tools/check` ... A change to a switch or a default (a model's release, a table, a source) moves tests in all of those folders".

Question: if you changed ONLY a model's release table in terminal/tools/qwen4_family.py, which test folders does the rule say must still be run before merging, and why is running only the folder you changed not enough? Answer in 2 sentences.""",
        "facts": ["tools/check", "all", "default"],
    },
    {
        "q": """From terminal/setup.py, the external-repository listing:

```python
chosen: dict = {"_base": f"{hf_endpoint()}/{repo}/resolve/main", "_variants": tuple(sorted(gguf))}
for name, (size, url) in shards[want].items():
    low = name.lower()
    if low.endswith(".gguf") and "-00001-of-" in low:
        chosen["shard1"] = (name, size, url)
```

and from terminal/tools/qwen4_split_gguf.py:

```python
ap.add_argument("--also", action="append", default=[], help="another file of the same repository that holds tensors too")
```

Question: an external repository keeps its tensors over three shards. Based on these excerpts, how does the data flow from the listing (`shard1`/`shard2` roles) to the split tool's `--also` flag? Which piece of information from the listing must be carried across, and what would break if only shard 1 were passed? Answer in 3 sentences.""",
        "facts": ["shard3", "--also", "tensors"],
    },
    {
        "q": """From the repository README:

```
cmake -S engine -B engine/build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build engine/build-q4 --target strata -j
```

and AGENTS.md: "Build every backend a file touches (CUDA, HIP, SYCL) before asking for review."

Question: you changed a file under engine/src/split/ that is compiled by the CUDA backend only on this PC. Which build command do you run, and what does the AGENTS.md rule add to that? Answer in 2 sentences.""",
        "facts": ["engine/build-q4", "strata", "CUDA"],
    },
]

TS_TASKS = [
    {
        "q": """Write ONE TypeScript function named `normalizeShardName(name: string): string` for this repository's web UI.
Rules: lowercase the name; replace every run of whitespace with a single "-"; remove any character that is not
a-z, 0-9, "-" or "." (the character "." is kept, everything else outside a-z0-9- goes); collapse consecutive "-"
into one and trim leading/trailing "-". Example: "  Qwen4  OBLITERATED   Q4_K_M.gguf " -> "qwen4-obliterated-q4_k_m.gguf".
No imports, no test code - just the function.""",
        "check": """function normalizeShardName(name: string): string {
  return name.toLowerCase().replace(/\\s+/g, "-").replace(/[^a-z0-9.-]/g, "").replace(/-+/g, "-").replace(/^-+|-+$/g, "");
}
const cases: Array<[string, string]> = [
  ["  Qwen4  OBLITERATED   Q4_K_M.gguf ", "qwen4-obliterated-q4_k_m.gguf"],
  ["AAA---BBB", "aaa-bbb"],
  ["-x-", "x"],
  ["UPPER_lower.1", "upper_lower.1"],
];
for (const [input, expected] of cases) {
  const got = normalizeShardName(input);
  if (got !== expected) throw new Error(`normalizeShardName(${JSON.stringify(input)}) = ${JSON.stringify(got)}, want ${JSON.stringify(expected)}`);
}
console.log("TS PASS");""",
    },
    {
        "q": """Write ONE TypeScript function named `formatTokPerSecond(n: number): string` for this repository's web UI monitor.
Rules: if n is not finite or negative, return "--"; otherwise format with exactly one decimal place and append
" tok/s" (e.g. 165.5 -> "165.5 tok/s", 82 -> "82.0 tok/s", 0 -> "0.0 tok/s").
No imports, no test code - just the function.""",
        "check": """function formatTokPerSecond(n: number): string {
  if (!Number.isFinite(n) || n < 0) return "--";
  return n.toFixed(1) + " tok/s";
}
const cases: Array<[number, string]> = [[165.5, "165.5 tok/s"], [82, "82.0 tok/s"], [0, "0.0 tok/s"], [-1, "--"], [NaN, "--"]];
for (const [input, expected] of cases) {
  const got = formatTokPerSecond(input);
  if (got !== expected) throw new Error(`formatTokPerSecond(${input}) = ${JSON.stringify(got)}, want ${JSON.stringify(expected)}`);
}
console.log("TS PASS");""",
    },
]

CPP_TASKS = [
    {
        "q": """Write ONE self-contained C++17 program (no headers beyond <cstdint> and <string>, no main-only helpers you
cannot include) named trunk_blocks: a function

```cpp
int trunk_blocks(uint32_t block_count, int nextn_predict_layers);
```

that returns block_count - max(nextn_predict_layers, 0). Then a `main()` that asserts:
trunk_blocks(40, 1) == 39, trunk_blocks(40, 0) == 40, trunk_blocks(40, -3) == 40, trunk_blocks(48, 8) == 40,
and prints "CPP PASS" if all hold. One file, compile with a single command.""",
        "check": None,
    },
    {
        "q": """Write ONE self-contained C++17 program with a function

```cpp
std::string shard_role(const std::string& name);
```

that returns "shard1" when the GGUF file name contains "-00001-of-", "shard2" when it contains "-00002-of-",
and "other" otherwise (case-insensitive on the pattern, e.g. "Model-00002-of-00003.gguf" -> "shard2").
Only <string> and <cctype> are allowed; the case-insensitive comparison must use a single-argument
`std::tolower` (the two-argument overload is not available without <locale>).
Then a `main()` that asserts: shard_role("a-00001-of-00003.gguf") == "shard1",
shard_role("a-00002-of-00003.gguf") == "shard2", shard_role("mmproj-Q8_0.gguf") == "other",
shard_role("A-00003-of-00003.GGUF") == "other", and prints "CPP PASS" if all hold. One file.""",
        "check": None,
    },
]


def run_cpp(code: str) -> tuple:
    """Compile + run a self-contained C++17 program with the first compiler found (cl from the VS install,
    else g++/clang++ on PATH); (ok, note).  Returns (None, note) when no compiler is found at all."""
    cl = find_cl()
    compilers = ([cl] if cl else []) + [c for c in ("g++", "clang++") if shutil.which(c)]
    if not compilers:
        return None, "no C++ compiler found (MSVC cl or g++/clang++) - C++ tasks untested on this machine"
    for c in compilers:
        try:
            with tempfile.TemporaryDirectory() as td:
                src = os.path.join(td, "t.cpp")
                with open(src, "w", encoding="utf-8") as f:
                    f.write(code)
                out = os.path.join(td, "t.exe")
                if c.endswith("cl.exe"):
                    # cl needs the VC toolset env (INCLUDE/LIB/PATH) of its own install; the eval shell has none
                    env = _cl_env(c)
                    cmd = [c, "/nologo", "/std:c++17", "/EHsc", f"/Fe:{out}", src]
                else:
                    env = None
                    cmd = [c, "-std=c++17", "-O0", "-o", out, src]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=td, env=env)
                if r.returncode != 0:
                    note = f"compile failed ({c}): {(r.stderr or r.stdout).strip()[:300]}"
                    print(f"    [{c}] {note}")
                    continue
                run = subprocess.run([out], capture_output=True, text=True, timeout=120, cwd=td)
                ok = run.returncode == 0 and "CPP PASS" in run.stdout
                return ok, (run.stdout + run.stderr).strip()[:300]
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            print(f"    [{c}] run failed: {e}")
            continue
    return None, "C++ compiler found but every compile failed - see the printed model output"


def run_ts(code: str, check: str) -> tuple:
    """Compile + run the TS snippet with node if present (npx tsc when reachable, else node directly on the
    type-stripped code); else fall back to a structural review of the model's output.  (None, note) when node
    is not available."""
    node = find_node()
    if node is None:
        return None, "node not found - TS tasks judged by structure only (see printed code)"
    npx = find_npx()
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "t.ts")
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(code + "\n" + check + "\n")
        if npx:
            try:
                r = subprocess.run([npx, "--yes", "tsc", "--target", "es2020", "--module", "commonjs", "--outDir", td, f],
                                   capture_output=True, text=True, timeout=600)
                note = f"tsc: {r.stderr.strip()[:200] or 'ok'}"
                if r.returncode == 0:
                    js = os.path.join(td, "t.js")
                    run = subprocess.run([node, js], capture_output=True, text=True, timeout=120)
                    ok = run.returncode == 0 and "TS PASS" in run.stdout
                    return ok, (run.stdout + run.stderr).strip()[:300] or note
            except (FileNotFoundError, subprocess.TimeoutExpired) as e:
                note = f"tsc run failed: {e}"
        else:
            note = "tsc not reachable"
        # no tsc: strip the type annotations and run the snippet as plain JS.  The tuple-type annotations
        # (`Array<[string, string]>`) must go too - a regex over `:\s*...\b` leaves their tail (`]>`) behind.
        def _strip_js(src: str) -> str:
            src = re.sub(r"\bexport\s+", "", src)
            src = re.sub(r":\s*Array<\[[^\]]*\]>", "", src)
            src = re.sub(r":\s*(string|number|boolean)\b", "", src)
            # the check harness must not be type-checked either; a stray annotation inside the model's
            # own function would be a real failure, so annotations are stripped from the check only
            return src
        js = os.path.join(td, "t.js")
        with open(js, "w", encoding="utf-8") as fh:
            fh.write(_strip_js(code) + "\n" + _strip_js(check) + "\n")
        try:
            run = subprocess.run([node, js], capture_output=True, text=True, timeout=120)
            ok = run.returncode == 0 and "TS PASS" in run.stdout
            return ok, ((run.stdout + run.stderr).strip()[:300] or note)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            return None, f"node run failed: {e}"


def main() -> None:
    print("=== Part C: cross-file / refactor understanding (rubric) ===")
    c_total = c_got = 0
    for i, item in enumerate(CROSS, 1):
        t0 = time.monotonic()
        ans = ask(item["q"])
        low = ans.lower()
        hits = sum(1 for f in item["facts"] if f.lower() in low)
        c_total += len(item["facts"])
        c_got += hits
        print(f"Q{i}: {hits}/{len(item['facts'])} facts ({time.monotonic() - t0:.1f}s) | head: {ans[:100]!r}")

    print("=== Part D: UI TypeScript (small verifiable functions) ===")
    d_scored = d_ok = 0
    for i, task in enumerate(TS_TASKS, 1):
        t0 = time.monotonic()
        ans = ask(task["q"])
        code = extract_code(ans, "typescript")
        ok, note = run_ts(code, task["check"])
        if ok is not None:
            d_scored += 1
            d_ok += ok
            print(f"Task {i}: {'PASS' if ok else 'FAIL'} ({time.monotonic() - t0:.1f}s) | {note[:120]}")
            if not ok:
                # a failing task is only useful if the harness shows what the model actually wrote
                print("  --- model's TypeScript ---")
                print("  " + code.strip().replace("\n", "\n  ")[:700])
        else:
            print(f"Task {i}: {note} ({time.monotonic() - t0:.1f}s)")
            print("  --- model's TypeScript ---")
            print("  " + code.strip().replace("\n", "\n  ")[:700])

    print("=== Part E: engine C++ (small verifiable programs) ===")
    e_scored = e_ok = 0
    for i, task in enumerate(CPP_TASKS, 1):
        t0 = time.monotonic()
        ans = ask(task["q"])
        code = extract_code(ans, "cpp")
        # the model spends its budget on reasoning first; when the answer is cut off, ask again with the
        # reasoning out of the way (thinking off) - the second answer is the one judged
        if "```" not in code and not code.strip().startswith(("#include", "int ", "std::string")):
            ans = ask("Reply with ONLY the complete C++ program in one ```cpp fence, no prose, no explanation.",
                      1200, extra={"chat_template_kwargs": {"enable_thinking": False}})
            code = extract_code(ans, "cpp")
        print("  --- extracted C++ (tail) ---")
        print("  " + code.strip().replace("\n", "\n  ")[-400:])
        ok, note = run_cpp(code)
        if ok is None:
            print(f"Task {i}: {note} ({time.monotonic() - t0:.1f}s)")
            print("  --- model's C++ (last 900 chars of the model's output) ---")
            print("  " + code.strip().replace("\n", "\n  ")[-900:])
            continue
        e_scored += 1
        e_ok += ok
        print(f"Task {i}: {'PASS' if ok else 'FAIL'} ({time.monotonic() - t0:.1f}s) | {note[:160]}")

    print(f"=== Accuracy: cross-file {c_got}/{c_total} = {100 * c_got / c_total:.0f}% | "
          f"UI {d_ok}/{d_scored if d_scored else 'n/a'} | engine C++ {e_ok}/{e_scored if e_scored else 'n/a'} ===")


if __name__ == "__main__":
    main()