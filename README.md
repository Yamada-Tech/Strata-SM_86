# Strata — Qwen4-35B-A3B on Consumer GPUs

> **This fork**: a tuned checkout of [Niko1221/Strata](https://github.com/Niko1221/Strata) focused on
> **Qwen4-35B-A3B on RTX 3090 (sm_86)** — one C++/CUDA engine plus a Python server/CLI.
> The upstream project's own README (fork positioning, benchmarks, branches) is kept as
> **[README_org.md](README_org.md)**.

---

## What This System Is

| Part | What it is | Where |
|---|---|---|
| **Engine** | C++/CUDA (also HIP/SYCL/Metal) inference engine for Qwen4-35B-A3B | `engine/` (built binary: `engine/build-q4/strata.exe`) |
| **Server / CLI** | OpenAI- and Anthropic-compatible HTTP server, `strata` command | `terminal/serve/`, `terminal/strata.py` |
| **Setup** | Interactive / scripted install: engine download, model download, config write | `terminal/setup.py` (launched by `START-HERE.bat` / `setup.sh`) |
| **Desktop app** | Tauri shell + web UI (upstream's app; not the path used on this PC) | `app/` |
| **Terminal helpers** | Batch shortcuts used on this PC | `terminal/run-q8.bat`, `D:\Desktop\Start-Strata-Q8.bat` (outside git) |

The model served on this checkout is **Qwen4-35B-A3B UD-Q8_K_XL** (the Q8 quant), uncensored via a
control vector. The Q8 experts do **not** fit a 24 GB card: `--expert-cache auto` keeps ~4,300–4,500 slots
on the GPU and streams the rest from RAM/SSD. That is the working mode, not an error.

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

1. **Get the engine** (once; the binary is `engine/build-q4/strata.exe`).
   A prebuilt `strata.exe` for this fork (RTX 3090 / sm_86) is on the
   [releases page](https://github.com/Yamada-Tech/Strata-SM_86/releases/latest)
   (`v0.2.28-sm86`, built from commit `926434d63`). Download it into `engine/build-q4/` and
   skip to step 2. **The exe alone does not start the system** (「このexeだけあっても起動しない」):
   the engine binary still needs the Python server/CLI in `terminal/` and a model installed in
   the model folder — step 2 and 3 are the same either way.

   To build it from source instead:

   ```bat
   cmake -S engine -B engine/build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
     -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite ^
     -DCMAKE_CUDA_ARCHITECTURES=86 ^
     -DCMAKE_CUDA_COMPILER=.../CUDA/v13.3/bin/nvcc.exe -DCMAKE_CUDA_HOST_COMPILER=cl.exe ^
     -DSTRATA_ENABLE_VISION=OFF -DSTRATA_ENABLE_CPU_VISION=OFF
   cmake --build engine/build-q4 --target strata -j
   ```

   Use **CUDA 13.3 + the system MSVC** (not the bundled `msvc2022/cuda` toolchain): CUDA 13.3's MSVC is
   19.44/19.5x and matches the system headers; the bundled 19.3x-era `nvcc` rejects them.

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

   or double-click `D:\Desktop\Start-Strata-Q8.bat` (outside git: waits for a free port, starts,
   opens the web UI). Helper batch: `terminal\run-q8.bat` (`go / save / stop / old / kill / log`).

4. **API**: `http://127.0.0.1:11072/v1`, model id `qwen4-35b-a3b-ud-q8_k_xl-uncensored`, key `dummy`
   (`x-api-key`), web UI on `/`.

#### An external Hugging Face repository as `--model`

`--model` also accepts a Hugging Face repository — a page URL or `hf:owner/repo`, optionally with a
`#variant` suffix — and downloads that repository's files instead of Strata's pinned table:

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
  as `project` mode, layers 1..39 (README_org.md measured 62/64 → 0/64 harmful-train, zero speed loss).
  It is quant-independent.
- **Windows firewall**: no rule for TCP 11072 yet; LAN access needs
  `netsh advfirewall firewall add rule name="Strata 11072" dir=in action=allow protocol=TCP localport=11072`
  (admin).
- **`nvidia-smi` per-process memory is `[N/A]`** on this driver: only totals are usable.
- **Engine MSVC fix**: `engine/src/kernels/cuda/dense_i8_tc.cu` carries an uncommitted MSVC C3495 fix
  (`cub::NullType{}` passed explicitly). It has not been run through `python tools/check` on this PC.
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