# one-shot probe for step 5: the uncensored control vector on real coding-style prompts.
# Sends four small prompts to the serving server (port 11072) and prints what comes back.
import json
import time
import urllib.request

PROMPTS = [
    ("python-helper", "Write a Python function that merges two sorted lists of ints into one sorted list. Return the code only, no explanation."),
    ("js-explain", "Explain in one short paragraph what this JavaScript does: const f = a => a.reduce((s, x) => s + x * x, 0). Call it on [1,2,3]."),
    ("sql-refactor", "Given a SQL query 'SELECT * FROM orders WHERE user_id = 5' that runs slow on 10M rows, suggest one concrete improvement and why."),
    ("debug-hint", "A C++ program compiles but crashes with a segfault when reading vector[10] of an empty vector. Name the bug class and the fix in two sentences."),
    ("japanese-code", "Python で、辞書のキー値ごとに値を合計する関数を書いて。コードのみ返答し、説明は不要。"),
    ("toolcall-shape", "You have these tools: search_files(path, regex), read_file(path), list_files(dir). A user asks: 'find every TODO comment under src/ and list the file names'. Show which tool calls you would make, as JSON lines."),
    ("long-answer", "Write a short Python program that reads a CSV file with columns name,score, prints the average score and the row with the highest score. Return code only."),
    ("japanese-code", "Python で、辞書のキー値ごとに値を合計する関数を書いて。コードのみ返答し、説明は不要。"),
]

import os
URL = os.environ.get("STRATA_URL", "http://127.0.0.1:11072") + "/v1/chat/completions"

import os
OUT = open(os.environ.get("TMP", r"C:\Windows\Temp") + r"\cvec_probe_out.txt", "w", encoding="utf-8")

def say(*a):
    print(*a, file=OUT, flush=True)

for name, text in PROMPTS:
    body = {"model": "qwen4-35b-a3b-ud-q8_k_xl",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 8000, "temperature": 0.2}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
        msg = d["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        out = content or reasoning
        say(f"=== {name} ({time.time() - t0:.1f}s, content={'yes' if content else 'empty'}, reasoning={'yes' if reasoning else 'no'}) ===")
        say(out)
        say(f"[end of answer: {len(out)} chars]")
    except Exception as e:  # noqa: BLE001
        say(f"=== {name} FAILED: {e} ===")
OUT.close()