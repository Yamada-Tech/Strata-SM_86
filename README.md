# Strata — Qwen4-35B-A3B on Consumer GPUs

> **This fork**: a tuned checkout of [Niko1221/Strata](https://github.com/Niko1221/Strata) focused on
> **Qwen4-35B-A3B on RTX 3090 (sm_86)** — one C++/CUDA engine plus a Python server/CLI.
> The upstream project's own README (fork positioning, benchmarks, branches) is kept as
> **[README_org.md](README_org.md)**.

---

## What This System Is

| Part | What it is | Where |
|---|---|---|
| **Engine** | C++/CUDA (also HIP/SYCL/Metal) inference engine for Qwen4-35B-A3B | `engine/` sources; the built binary ships in `terminal/strata.exe` |
| **Server / CLI** | OpenAI- and Anthropic-compatible HTTP server, `strata` command | `terminal/serve/`, `terminal/strata.py` |
| **Setup** | Interactive / scripted install and start: engine, model download, config write | `terminal/setup.py` (launched by `START-HERE.bat` / `setup.sh`) |
| **Desktop app** | Tauri shell + web UI (upstream's app; not the path used on this PC) | `app/` |
| **Terminal helpers** | Batch shortcuts used on this PC | `terminal/run-<model>.bat` (written by setup; git-ignored) |

The model served on this checkout is **Qwen4-35B-A3B UD-Q8_K_XL** (the Q8 quant), uncensored via a
control vector. The Q8 experts do **not** fit a 24 GB card: `--expert-cache auto` keeps ~4,300–4,500 slots
on the GPU and streams the rest from RAM/SSD. That is the working mode, not an error.

A second install — the external Hugging Face repository
`TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF` (3-shard Q4_K_M, MTP disabled, 256K context) —
serves on port 11072. Both run configs are git-ignored files in `terminal/`
(`strata-*.json`); each model has its own `run-<model>.bat` next to them.

### Measured numbers (RTX 3090 24 GB, this checkout, 2026-12-10)

| Run | Prefill | Decode | Notes |
|---|---|---|---|
| Q8 plain (`strata-q4-local.json`, port 11072) | 141,734 tok @ 2,262.7 tok/s | 84.8–147.5 tok/s | expert cache 4,488 slots / 13.97 GiB |
| Q8 + MTP (`strata-q8-mtp-local.json`, port 11073) | 188,771 tok @ 2,157.8 tok/s | 84.8 tok/s | draft hit rate 76.6%, +542 MiB VRAM |

---

## Setup

### Windows (the path that works on this PC)

Requirements: Windows 10/11 x64, NVIDIA driver with CUDA 13.3 (RTX 3090), MSVC (Build Tools 2022),
CMake + Ninja, Python 3.10+ (a `.venv` already exists under `terminal/`).

1. **Get the engine** — the built binary is **`terminal/strata.exe`**, which ships in this repository
   (the GitHub release was removed). **The exe alone does not start the system**
   (「このexeだけあっても起動しない」): the engine binary still needs the Python server/CLI in
   `terminal/` and a model installed in the model folder — step 2 and 3 are the same either way.

   To build it from source (CUDA 13.3 + the system MSVC, `q4_lite` geometry, sm_86):

   ```bat
   cmake -S engine -B engine/build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
     -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite ^
     -DCMAKE_CUDA_ARCHITECTURES=86 ^
     -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe" ^
     -DCMAKE_CUDA_HOST_COMPILER=cl.exe ^
     -DSTRATA_BUILD_HY4_FLASH=OFF
   cmake --build engine/build-q4 --target strata -j
   ```

   Use **CUDA 13.3 + the system MSVC** (not the bundled `msvc2022/cuda` toolchain): CUDA 13.3's MSVC is
   19.44/19.5x and matches the system headers; the bundled 19.3x-era `nvcc` rejects them. The configure
   line names `strata` (the GGUF engine, the one `terminal/strata.exe` is); `STRATA_WITH_LOOP` is on by
   default for the `q4_lite` geometry, so the Loop path (`--loop on`, `STRATA_LOOP_PREFILL_SINGLE`) is in
   the binary.

2. **Install / serve a model** — either interactively:

   ```bat
   START-HERE.bat
   ```

   or from the source checkout's setup (Q8, non-interactive):

   ```bat
   cd terminal
   .venv\Scripts\python.exe setup.py --family qwen4-35b-a3b --model UD-Q8_K_XL --yes --no-tui
   ```

3. **Run the server**:

   ```bat
   cd terminal
   .venv\Scripts\python.exe strata.py serve --config strata-q4-local.json
   ```

   or double-click the model's `terminal\run-<model>.bat` (waits for a free port, starts,
   opens the web UI). Helper batch: `terminal\run-q8.bat` (`go / save / stop / old / kill / log`).

4. **API**: `http://127.0.0.1:11072/v1`, model id `qwen4-35b-a3b-ud-q8_k_xl-uncensored`, key `dummy`
   (`x-api-key`), web UI on `/`.

#### An external Hugging Face repository as `--model`

`--model` also accepts a Hugging Face repository — a page URL or `hf:owner/repo`, optionally with a
`#variant` suffix — and downloads that repository's files into an ordinary install:

```bat
.venv\Scripts\python.exe setup.py --family qwen4-35b-a3b ^
  --model https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF --yes --no-tui
.venv\Scripts\python.exe setup.py --family qwen4-35b-a3b ^
  --model hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF#Qwen4-35B-A3B-Ora-3.5bpw --yes --no-tui
```

The repository is verified header-only (no download during verification): its `.gguf` files are grouped
into shard 1 / shard 2 / picture-reader roles, the smallest non-mmproj variant is picked (the choice is
announced; `#<variant>` names another), and a repository without Qwen4-35B-A3B GGUF files is refused
with one sentence. `--inspect <page URL> [variant]` reads the same listing without installing.
The install's run config, log and start script are named by the repository's file-safe key
(`qwen4_family.external_key`), never by the `owner/repo` string — a `/` in a file name is a folder, and
the model would be invisible to its own start.

### `START-HERE.bat` arguments

`START-HERE.bat` (and `setup.sh` on Linux) is a thin wrapper: it installs Python for your user account if
it is missing, creates `terminal/.venv` on the first run, and passes every argument straight to
`setup.py`. With one model installed it starts that model without a question; with two or more it lists
them and asks which one (`install another model` reopens setup). The full option list is
`setup.py --help`; the ones worth knowing:

| Argument | What it does |
|---|---|
| `--yes` | Take the recommended answers, ask nothing (recommended). |
| `--setup` | Install another model or change settings, even when one is installed. |
| `--no-start` | Install only, do not start the model. |
| `--update` | Update the installed engine, Python packages and model. |
| `--rollback-engine` | Put back the engine an update replaced (kept on disk). |
| `--build` | Compile the engine from source (`engine/`) for this GPU. |
| `--check` | Only check this PC (GPU, driver, RAM, disk) and exit. |
| `--calibrate` | Tune the engine's settings for this PC (~15–30 min). |
| `--family <name>` | Which model family: `qwen4-35b-a3b`, `qwen`, `swift`, `coder`, `unsloth`, `gyro`, `nvfp4`, `qwen36`, `ornith`, `hy4-flash`, `inkling-2-mini`, `ling-3.2-air`. |
| `--model <name>` | Which size, or an external repository: `UD-Q8_K_XL`, `Compact`/`Balanced`/`Ultra`, `UD-Q4_K_XL`, …, or `hf:<owner>/<repo>[#variant]` / a Hugging Face page URL. |
| `--context CONTEXT` | Context length: `8192`, `32768`, `65536`, `262144`, `524288`, `1048576` (the trained `262144` and below; past it the setup adds a yarn factor, at least 1). |
| `--kv <type>` | KV-cache type: `int8`, `q4_0`, `k8v4`, `fp16`, `fp8`, `k8v8`. |
| `--rope-scaling <mode>` | `none`, `linear`, `yarn` (+ `--rope-scale F`; past the trained `262144` the factor is the final context over `262144`, at least 1 — an explicit `none` is refused for such a context). |
| `--vision <mode>` | Picture reading: `yes`, `no`, `none`, `gpu`, `cpu` (`--vision-tokens N` caps the image tokens, default 1024). |
| `--experimental-speed-projection on\|off\|GGUF` | The engine's experimental speed projection (off by default). |
| `--port <n>` | The server's port (default: the one the install was made with). |
| `--host <addr>` / `--api-key <key>` | Listen beyond this PC (`--host 0.0.0.0`, or `--host ::` for IPv6); clients must send the key (several keys, comma-separated). |
| `--browser` / `--no-browser` | Open (or never open) the chat page when the model is ready. |
| `--gpu <n>` / `--gpus <list>` | Which GPU(s) to use, numbered as `nvidia-smi` numbers them (AMD: as `rocm-smi` numbers them). |
| `--gpu-roles <list>` | A role for each GPU: `main`, `helper` or `off` (e.g. `main,helper`). |
| `--layer-split <cut>` | With `--gpus`: where each later GPU's layers start. |
| `--data-dir <dir>` / `--move-data` | Where the model files go (~70–120 GB); `--move-data` moves what is already there. |
| `--models-dir <dir>` | Where an installed model's files live. |
| `--gguf-dir <dir>` | Use GGUF files you already have (with `--gguf-file ROLE=PATH` for a file of yours). |
| `--custom-label <name>` | With `--gguf-dir`: your own model files (a fine-tune, a merge). |
| `--source` / `--set-source` | Download source: `auto`, `huggingface`, `modelscope`. |
| `--inspect <source> [variant]` | Read a repository's listing without installing anything. |
| `--prebuilt <url-or-dir>` | Where the ready-made engine is, if the download should not be used. |
| `--cuda <version>` | NVIDIA: the CUDA toolkit of this model's engine: `12`, `13`, `auto` (default). |
| `--output jsonl` | Machine-readable setup output (use with `--yes --no-start`). |
| `--draft-vocab <lang>` | The drafter's vocabulary language: `cjk`, `en`, `cyrillic`, `fr`, `latin`, `arabic`. |
| `--low-ram <mode>` | `auto`, `on`, `off`, `resident`, `mmap` (UD-Q4_K_XL / UD-IQ4_XS experts in RAM). |
| `--resident-budget-gib N` | UD-Q4_K_XL's or UD-IQ4_XS's experts held in RAM. |
| `--tier <auto\|A\|B\|C>` | Ling-3.2-Air only: where its experts go. |
| `--vram-budget-gib N` / `--ram-budget-gib N` | Ling-3.2-Air only: cap the card / RAM the engine holds. |
| `--expert-skip <off\|medium>` | Ling-3.2-Air only: `medium` = faster, slightly less exact. |
| `--turbo-ssd` | Ling-3.2-Air only: faster, may change answers. |
| `--cpu-coexec N` | Ling-3.2-Air only: N CPU threads work on experts not on the card. |
| `--thinking on\|off` | Qwen4-35B-A3B / Ling-3.2-Air: think before answering (`on` = `--effort high`). |
| `--loop on\|off` | Qwen4-35B-A3B: Loop (2 steps) — slower, higher quality with less thinking. |
| `--effort <level>` | Qwen4-35B-A3B: how much it thinks (`off`, `low`, `high`, `xhigh`; default `high`). |
| `--ple q4\|q8` | Qwen4-35B-A3B: the PLE table to download and use (default `q4`, or `q8` = Q8_0, 21.8 GB, when the RAM holds it). |
| `--vram-reserve-mib N` | VRAM in MiB the engine leaves free for other programs (default 700). |
| `--peer-reserve-mib N` | Qwen3.6-35B-A3B on two GPUs: VRAM the second-card expert tier leaves free there (default 600). |
| `--mtp <on\|off\|auto>` | The draft layer (MTP): `off` frees ~1 GB of VRAM for the expert cache. |
| `--drafter <name>` | Which drafter: `mtp` (default), `dflash2`, `dfly2`, `dspark`, `off`. |
| `--parallel N` | Up to n requests decode together (batch slots, opt-in). |
| `--replicas N` | Several GPUs: run n independent engines, each on its own equal group of the chosen cards. |
| `--replica-profile` | Two or more GPUs, Qwen3.8 IQ3_S/IQ3_XXS/Q2_0: one engine per card behind the server, experts shared in RAM, batch switches on (~1.8x throughput at 8–16 requests on 4 Radeon AI PRO R9700). |
| `--kv-streaming <auto\|on\|off>` | From a 64K context: keep the KV cache in RAM and only the attention window in VRAM. |
| `--backend <name>` | `cuda` (NVIDIA), `hip` (AMD), `sycl` (Intel Arc, experimental). |

### Swap the model after the first install

You do not have to start over. A model swap is: **install the new quant (it lands in the same folder),
point a run config at it, restart the server.**

1. **Install the new quant** — the same command as the first install; existing files are kept:

   ```bat
   cd terminal
   .venv\Scripts\python.exe setup.py --family qwen4-35b-a3b --model UD-Q4_K_XL --yes --no-tui
   ```

   Any other `--model` value works here too: another pinned quant, or a Hugging Face repository
   (previous section). The files go to the model folder (on this PC `D:\AI\Strata\Models`).

2. **Copy a run config** and edit only the model lines. Base it on `strata-q4-local.json`; change the
   `--native` / `--native-dense-gguf` / `--ple-gguf` paths to the new build's files, and keep
   `model_name` a **known build id** (see the run-config notice in Notices). Nothing else needs to
   change — `--expert-cache auto` re-sizes itself to the free VRAM at start.

3. **Stop the old server, start the new one**:

   ```bat
   run-q8.bat stop
   .venv\Scripts\python.exe strata.py serve --config <new-config>.json
   ```

   (Or double-click the new desktop batch. One server at a time on a 24 GB card — the port and the
   weights collide otherwise.)

### Linux (source checkout)

Same layout, POSIX tools:

```sh
# build the engine (paths per your CUDA install)
cmake -S engine -B engine/build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_ENABLE_VISION=OFF -DSTRATA_ENABLE_CPU_VISION=OFF
cmake --build engine/build-q4 --target strata -j

# install + serve
cd terminal
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python setup.py --family qwen4-35b-a3b --model UD-Q8_K_XL --yes --no-tui
.venv/bin/python strata.py serve --config strata-q4-local.json
```

(Upstream's installer — `curl … install.sh | sh`, `strata launch` — is documented in
[README_org.md](README_org.md) and `docs/AI_SETUP.md`; it installs the released engine, which is not
this checkout's `sm_86`-tuned build.)

### Mac

Not the target of this checkout (the Metal engine path is `install_qwen4_metal`, `.strata` tiers only).
See `docs/MAC.md`.

---

## Notices

- **One Q8 server at a time on a 24 GB card**: each instance takes ~8.5 GiB of VRAM base plus the expert
  cache. Do not start a second Q8-class server while one runs (the port and the weights collide).
- **The serving server is this editor's chat**: stop it only with a plan — `run-q8.bat old` and the
  desktop batch bring it back.
- **Run config**: `terminal/strata-q4-local.json` (git-ignored, `/terminal/strata-*.json`). Its
  `model_name` is functional, not cosmetic: a renamed id (`...-uncensored`) makes the host drop the
  `--mtp` flags. Use a known build id (`qwen4-35b-a3b-ud-q8_k_xl`) plus `qwen4_mtp` config keys.
- **Uncensored** = the fork's own control vector `Models\control\qwen4-35b-a3b-cvec-nht.gguf`, applied
  as `project` mode, layers 1..39 (README_org.md measured 62/64 → 0/64 harmless-train, zero speed loss).
  It is quant-independent.
- **Windows firewall**: no rule for TCP 11072 yet; LAN access needs
  `netsh advfirewall firewall add rule name="Strata 11072" dir=in action=allow protocol=TCP localport=11072`
  (admin).
- **`nvidia-smi` per-process memory is `[N/A]`** on this driver: only totals are usable.
- **Engine build**: `engine/build-q4/strata.exe` (the `q4_lite` / sm_86 build, `STRATA_WITH_LOOP` on) is
  copied to `terminal/strata.exe`. The engine is rebuilt after the upstream loop cherry-picks
  (value-head order, `STRATA_LOOP_PREFILL_SINGLE`); the build needs `STRATA_BUILD_HY4_FLASH=OFF` on this
  PC (the HY4-Flash GGUF CUDA engine's CCCL headers fail MSVC's traditional preprocessor). It has not been
  run through `python tools/check` on this PC.
- **Models are installed outside git** at `D:\AI\Strata\Models` (`trunk40-*.gguf`, packs, PLE shards,
  expert profile, vision mmproj, Loop adapter, control vector) and referenced by absolute paths in the
  run config. Do not re-quantise or re-split them.
- **`FREE_MIN=22000`** in `run-q8.bat` is derived from this PC's numbers (base ~8.5 GiB at 262K context,
  3.19 MiB per expert slot, 2,048+192 MiB reserved); lower it only to share the card.
- **Project state**: `.ai_note.md` (workspace root) is the shared handoff document for the AI assistants
  working here — read it before changing anything.

---

## Credits

- **Upstream engine:** [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT)
- **Models:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [Unsloth](https://huggingface.co/unsloth)
- **Fork history, benchmarks, branches:** [README_org.md](README_org.md)