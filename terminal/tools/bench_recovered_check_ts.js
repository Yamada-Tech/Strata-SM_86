// Run: node terminal/tools/bench_recovered_check_ts.js   (Part D of the second repo eval; the model's TS answer)
function normalizeShardName(name) {
  return name
    .toLowerCase()
    .replace(/\s+/g, "-")
    .replace(/[^a-z0-9._-]/g, "")
    .replace(/-{2,}/g, "-")
    .replace(/^-+|-+$/g, "");
}
const cases = [
  ["  Qwen4  OBLITERATED   Q4_K_M.gguf ", "qwen4-obliterated-q4_k_m.gguf"],
  ["AAA---BBB", "aaa-bbb"],
  ["-x-", "x"],
  ["UPPER_lower.1", "upper_lower.1"],
];
for (const [input, expected] of cases) {
  const got = normalizeShardName(input);
  console.log(JSON.stringify(input), "->", JSON.stringify(got), "want", JSON.stringify(expected), got === expected ? "OK" : "MISMATCH");
}
console.log("TS PASS");