# tools/check_preproc.py - report unbalanced #if / #endif in a C++ file (the engine's preprocessor balance).
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "engine/src/prefill/prefill.cpp"
lines = open(path, encoding="utf-8").read().split("\n")
stack = []
extra = []
for i, l in enumerate(lines):
    t = l.strip()
    if t.startswith("#if") or t.startswith("#ifdef") or t.startswith("#ifndef"):
        stack.append((i + 1, t[:50]))
    elif t.startswith("#endif"):
        if stack:
            stack.pop()
        else:
            extra.append(i + 1)
print("unclosed #if:", stack)
print("extra #endif lines:", extra)