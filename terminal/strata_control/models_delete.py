"""Delete one installed model: the files Strata downloaded and prepared for it, and its run settings (`START-HERE.bat --delete-model`).

Why it exists.  Setup writes a lot for one model - the shards (tens of GB), the prepared trunk view of the same size, the pack,
the tokenizer, the draft layer, the picture reader - and nothing took it back.  `strata models reset` and the app's reset remove
the settings only (model_reset.py), and `strata models remove` answers for the person's own custom builds, so a person who
wanted a model off the disk had to find the folders by hand.

What a delete does (a run that gets no yes only prints the plan and changes nothing):
  * every file and folder the run config names as model material: the shards, the trunk view, the pack and tokenizer, the
    draft layer, the Loop adapter, the control vector, the picture reader, and their marks and stamps;
  * the run settings of the model: `model_reset.apply` moves the config to `<name>.json.reset-<time>.bak` and removes it with
    its log, start scripts and Chat settings, deletes the model's presets and forgets its calibration.
  * the plan says the bytes it gives back.

What it never touches:
  * a file another installed model names - shard 2 (the PLE table) and the picture reader are one file for every quant of a
    family, so deleting UD-Q4_K_XL leaves them for UD-Q8_K_XL: each kept path is listed with the reason;
  * the person's own model files (`--gguf-dir`, a custom build): `strata models remove` is the command for those, and Strata
    never deletes files in a folder of its own choosing (AGENTS.md "Do Not");
  * engine components and anything outside the data folder.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

#: the engine flags of a run config whose one value names a model file or folder Strata downloaded or prepared
FILE_FLAGS = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--ple-quant",
              "--mtp", "--mtp-rt", "--loop-adapter", "--dflash2", "--dfly2", "--vision",
              "--control-vector-scaled", "--control-vector", "--cvec")
#: the run config's own keys whose value names a model file or folder (its log is not here: model_reset's sidecars
#: take the config, its log, its start scripts and its Chat settings together)
FILE_KEYS = ("tokenizer", "qwen4_mtp", "qwen4_loop", "qwen4_cvec", "own_gguf_dir")
#: the tails that belong to a downloaded or prepared file: its finish mark, its tool stamp, a half-finished download
SIDECAR_SUFFIXES = (".done", ".part", ".part.src", ".part.chunks", ".prepared.json", ".bad", ".joining",
                    ".strata-prepared.json")
#: a file of a multi-shard download: the name ends with `-00001-of-00002.gguf` (a prepared file of an older name carries
#: something after the number, `...-00002-of-00002-view.gguf`, and is not one of the set)
SHARD_IN_SET = re.compile(r"-\d{5}-of-\d{5}(\.[A-Za-z0-9]+)?$", re.I)
#: the items of a data folder (any spelling of the name, as models_move reads them): a path under one of them is
#: Strata's own file, made by an install; anything else (an engine component, a folder of the person's) is never deleted
DATA_ITEMS = ("models", "packs", "mtp")

#: one line for a kept path another installed run config names
SHARED_WORDS = "another installed model uses it"
#: a name every quant of a family reads as ONE file, so it stays with the family even when one model's settings name it:
#: shard 2 (the PLE table), the picture reader, the expert profile and the Loop adapter (setup downloads each once)
SHARED_NAMES = ("-00002-of-", "mmproj", "expert-profile", "-loop")
SHARED_NAME_WORDS = "every quant of this family reads the same file (shard 2, the picture reader, the expert profile, Loop)"
SHARED_MTP_WORDS = "the draft layer of this data folder belongs to every model installed here (it is fetched once)"
OUTSIDE_WORDS = "it is a program of an installed engine component, not model material"
OWN_WORDS = "they are your own model files (--gguf-dir): Strata does not delete them"
CUSTOM_WORDS = "it is one of your own builds: `strata models remove` takes it off Strata's list, your files stay"
SHARED_HINT = "Shard 2, the picture reader, the expert profile and Loop are one file for every quant of a family, so they stay."


def size_words(num_bytes: object) -> str:
    """Bytes in the words a person reads: "24 GB", "1.4 GB", "300 MB"."""
    n = max(int(num_bytes or 0), 0)
    gb = n / 1e9
    if gb >= 10:
        return f"{gb:.0f} GB"
    if gb >= 1:
        return f"{gb:.1f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.0f} MB"
    return f"{n / 1e3:.0f} KB"


def read_json(path: Path) -> dict:
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def tag_of(config_path: Path) -> str:
    """The model's tag from its run config's name: `strata-qwen4-35b-a3b-ud-q8_k_xl.json` -> `qwen4-35b-a3b-ud-q8_k_xl`."""
    stem = Path(config_path).stem
    return stem[len("strata-"):] if stem.startswith("strata-") else stem


def matches(name: str, config_path: Path, cfg: dict) -> bool:
    """Does `name` (the `--delete-model` answer) name this model: its tag, its config's `model_name`, its size on its own,
    case-insensitively, with or without the family tag in front."""
    want = str(name or "").strip().lower()
    if not want:
        return False
    tag = tag_of(config_path).lower()
    model_name = str(cfg.get("model_name") or "").lower()
    for cand in (tag, model_name, model_name.rsplit("-", 1)[-1] if model_name else "", tag.rsplit("-", 1)[-1]):
        if cand and (cand == want or cand.endswith("-" + want) or cand == "qwen4-35b-a3b-" + want):
            return True
    return False


def model_paths(cfg: dict) -> list[str]:
    """Every path a run config names as model material: the files behind its engine flags and its own keys, the picture
    reader and its model, the log.  A path of the engine package is model material to the config and is kept by `plan`
    (it is outside the data folder).  The order is the config's; duplicates fall out."""
    out: list[str] = []

    def add(value) -> None:
        text = str(value or "").strip().strip('"')
        if text and text not in out:
            out.append(text)

    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    for i, token in enumerate(args):
        if isinstance(token, str) and token in FILE_FLAGS and i + 1 < len(args):
            nxt = args[i + 1]
            if isinstance(nxt, str) and not nxt.startswith("-"):
                add(nxt)
    for key in FILE_KEYS:
        add(cfg.get(key))
    vision = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}
    add(vision.get("mmproj"))
    add(vision.get("model"))
    add(vision.get("exe"))          # the picture program of an installed engine component: named, and kept (it is no model's)
    return out


def folder_bytes(path: Path) -> int:
    """The bytes under a folder (0 when it is not there), following nothing."""
    total = 0
    for _root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(_root) / name).stat().st_size
            except OSError:
                pass
    return total


def _bytes_of(path: Path) -> int:
    try:
        return folder_bytes(path) if path.is_dir() else path.stat().st_size
    except OSError:
        return 0


def _inside(child: Path, parent: Path) -> bool:
    c, p = os.path.normcase(os.path.abspath(child)), os.path.normcase(os.path.abspath(parent))
    return c == p or c.startswith(p.rstrip(os.sep) + os.sep)


def marks_of(path: Path) -> list[Path]:
    """The mark and stamp files that belong to one model file: its finish mark, its tool stamp, a half-finished download."""
    return [path.with_name(path.name + suffix) for suffix in SIDECAR_SUFFIXES]


def _norm(name: str) -> str:
    """A model name as a file name spells it: lower-case, "_" as "-" (`ud_q4_k_xl` and `UD-Q4_K_XL` are one name)."""
    return str(name).lower().replace("_", "-")


def shared_name(name: str) -> bool:
    """Is this a file every quant of a family shares (setup downloads it once): shard 2, the picture reader, the expert
    profile?  Such a file is never removed with one model."""
    low = str(name).lower()
    return any(part in low for part in SHARED_NAMES)


def data_item_of(path) -> str | None:
    """Which item of a data folder a path sits in: `<data>/models/<tag>/x.gguf` -> "models", `<data>/packs/<tag>` ->
    "packs", `<data>/mtp/rt` -> "mtp" (any spelling of the item, the way models_move.py reads them); None when the path
    is in none of them (an engine component, a folder of the person's)."""
    p = Path(str(path))
    for i, part in enumerate(p.parts[:-1]):
        if part.lower() in DATA_ITEMS:
            return part.lower()
    return None


def data_root_of(path) -> Path | None:
    """The data folder a path sits in (`<data>/models/...`, `<data>/packs/...`, `<data>/mtp...`): the layout that says a
    file was made by an install.  None when it is in none of them: only a file inside Strata's own layout is ever removed.
    The data folder a run config was installed with is its own, which a later `--data-dir` does not move, so the layout is
    the test and not a comparison with the folder settings.json remembers."""
    p = Path(str(path))
    for i, part in enumerate(p.parts[:-1]):
        if part.lower() in DATA_ITEMS:
            return Path(*p.parts[:i])
    return None


def plan(config_path: Path, *, data: Path, configs=(), keep_files: bool = False,
         setup_module=None, presets_module=None, profiles_module=None) -> dict:
    """What a delete of this model would remove, and what it would keep with the reason.

    `data` is the data folder (its `models`, `packs`, `mtp` items are Strata's own); `configs` are the other installed
    run configs, whose model paths are never removed.  `keep_files` True asks for the settings only, which is what
    `model_reset` does.  A custom build (the person's own files) is refused: `refused` carries the sentence."""
    config_path = Path(config_path)
    cfg = read_json(config_path)
    data = Path(data)
    removed: list[dict] = []
    kept: list[dict] = []
    if keep_files:
        settings = model_reset_plan(config_path, setup_module=setup_module, presets_module=presets_module,
                                    profiles_module=profiles_module) if setup_module is not None else None
        return {"model": tag_of(config_path), "config": str(config_path), "remove": [], "kept": [], "bytes": 0,
                "keep_files": True, "settings": settings}
    if cfg.get("custom") is True:
        return {"model": tag_of(config_path), "config": str(config_path), "refused": CUSTOM_WORDS,
                "remove": [], "kept": [], "bytes": 0, "keep_files": keep_files}

    other: set[str] = set()
    for other_path in configs:
        if os.path.normcase(os.path.abspath(str(other_path))) == os.path.normcase(os.path.abspath(str(config_path))):
            continue
        other.update(os.path.normcase(os.path.abspath(str(p))) for p in model_paths(read_json(Path(other_path))))
    own = str(cfg.get("own_gguf_dir") or "")

    seen: set[str] = set()
    for raw in model_paths(cfg):
        for target in [Path(raw), *([Path(raw).parent] if Path(raw).name == "tokenizer" else [])]:
            key = os.path.normcase(os.path.abspath(str(target)))
            if key in seen:
                continue
            if any(_inside(target, Path(item["path"])) for item in removed):
                continue                       # a folder already on the list (the pack and its tokenizer) takes it along
            seen.add(key)
            if not target.exists():
                continue
            if own and _inside(target, Path(own)):
                kept.append({"path": str(target), "reason": OWN_WORDS})
                continue
            if data_root_of(target) is None:      # a program of an engine component: no model's material, whoever names it
                kept.append({"path": str(target), "reason": OUTSIDE_WORDS})
                continue
            if key in other:
                kept.append({"path": str(target), "reason": SHARED_WORDS})
                continue
            if data_item_of(target) == "mtp":      # <data>/mtp/rt is fetched once for every model of this data folder
                kept.append({"path": str(target), "reason": SHARED_MTP_WORDS})
                continue
            if target.is_file() and shared_name(target.name):
                kept.append({"path": str(target), "reason": SHARED_NAME_WORDS})
                continue
            removed.append({"path": str(target), "bytes": _bytes_of(target), "kind": "folder" if target.is_dir() else "file"})
            for mark in marks_of(target) if target.is_file() else []:
                # the finish mark, the tool stamp and a half-finished download of a file go with it; a folder takes its
                # own stamp with the folder, so counting it here would count its bytes twice
                if mark.is_file() and not any(_inside(mark, Path(item["path"])) for item in removed):
                    removed.append({"path": str(mark), "bytes": _bytes_of(mark), "kind": "mark"})

    # What goes is what this model's own settings name, plus the marks of those files - nothing is guessed from a folder:
    # the Qwen4 model folder holds every quant installed here, so a file name scan would take another quant's trunk view.
    # A file of this model's own name that the settings do not name (an older name, the trunk view of an install before
    # the variant-naming fix) is LISTED as left over, so the person sees what is still holding space, and stays.
    size = _norm(tag_of(config_path).rsplit("-", 1)[-1])
    leftover: list[str] = []
    for folder in {Path(raw).parent for raw in model_paths(cfg)}:
        if not folder.is_dir() or data_root_of(folder) is None:
            continue
        for entry in sorted(folder.iterdir()):
            if not size or size not in _norm(entry.name):
                continue                                  # a name of another quant of this family
            if any(os.path.normcase(os.path.abspath(item["path"])) == os.path.normcase(os.path.abspath(str(entry)))
                   for item in removed):
                continue                                  # the settings name it: it is already on the list
            if entry.is_file() and not shared_name(entry.name) and SHARD_IN_SET.search(entry.name):
                # one shard of this quant's own set (the file the setup downloaded and built the trunk view from): the
                # settings name the view, not the shard, so the settings alone would leave the download behind
                removed.append({"path": str(entry), "bytes": _bytes_of(entry), "kind": "file"})
                for mark in marks_of(entry):
                    if mark.is_file():
                        removed.append({"path": str(mark), "bytes": _bytes_of(mark), "kind": "mark"})
                continue
            leftover.append(str(entry))

    settings = None
    if setup_module is not None:
        settings = model_reset_plan(config_path, setup_module=setup_module, presets_module=presets_module,
                                    profiles_module=profiles_module)
    return {"model": tag_of(config_path), "config": str(config_path), "remove": removed, "kept": kept,
            "bytes": sum(item["bytes"] for item in removed), "keep_files": keep_files, "settings": settings,
            "leftover": leftover}


def model_reset_plan(config_path: Path, **kw) -> dict:
    """The settings part of the plan (strata_control/model_reset.py).  A broken import in a test of this module alone
    leaves the settings unlisted rather than failing the file plan."""
    from strata_control import model_reset
    return model_reset.plan(Path(config_path), **kw)


def apply(config_path: Path, *, data: Path, configs=(), keep_files: bool = False,
          setup_module=None, presets_module=None, profiles_module=None, launch_dir=None) -> dict:
    """Do what `plan` says: remove the model's files, then its settings (model_reset.apply keeps a copy of the config in
    `<name>.json.reset-<time>.bak`).  Returns the plan plus what was `removed`, what `failed` and the freed bytes.
    A file that cannot be removed is listed and the rest goes on."""
    config_path = Path(config_path)
    p = plan(config_path, data=data, configs=configs, keep_files=keep_files, setup_module=setup_module,
             presets_module=presets_module, profiles_module=profiles_module)
    if p.get("refused"):
        return dict(p, removed=[], failed=[], freed=0)
    removed: list[str] = []
    failed: list[str] = []
    freed = 0
    parents: list[Path] = []
    for item in p["remove"]:
        target = Path(item["path"])
        try:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            removed.append(str(target))
            freed += item["bytes"]
            parents.append(target.parent)
        except FileNotFoundError:
            pass
        except OSError as e:
            failed.append(f"{target.name}: {e.strerror or e}")
    for folder in sorted(set(parents), key=lambda pth: len(pth.parts), reverse=True):
        # a model's own folder is empty now, so it goes with it (rmdir refuses a folder with anything left in it).  It
        # stops at the models / packs item of the data folder: that library is setup's own, and the next install fills it
        cand = folder
        while data_item_of(cand) is not None and cand.name.lower() not in DATA_ITEMS:
            try:
                cand.rmdir()
                removed.append(str(cand))
            except OSError:
                break
            cand = cand.parent
    if setup_module is not None:     # the run settings go in both shapes: --keep-files asks for the settings only
        from strata_control import model_reset
        try:
            done = model_reset.apply(config_path, setup_module=setup_module, presets_module=presets_module,
                                     profiles_module=profiles_module, launch_dir=launch_dir)
        except OSError as e:
            failed.append(str(e))
            done = {}
        removed.extend(done.get("removed") or [])
        if done.get("backup"):
            p["backup"] = done["backup"]
        for item in done.get("failed") or []:
            failed.append(item)
    return dict(p, removed=removed, failed=failed, freed=freed)


def serving_words(serving: list[dict]) -> str:
    """One plain sentence when an engine is loaded: deleting files under a running engine is refused.  The sentence names
    the way to stop it (`strata launch --stop`) and never stops anything itself - a serving model is the person's to stop."""
    names = [str(item.get("profile") or "a running Strata server") for item in serving]
    who = names[0] if len(names) == 1 else ", ".join(names)
    return (f"{who} is serving: stop it first (`strata launch --stop`, or close the app), then run this again. "
            "Nothing was deleted.")


def words(p: dict, applied: bool = False) -> str:
    """The plan in plain lines: what goes, what stays and why, and the bytes.  `applied` says it was done."""
    lines: list[str] = []
    if p.get("refused"):
        return f"  {p['model']}: {p['refused']}."
    head = "Removed" if applied else "This would remove"
    lines.append(f"  {head} {p['model']}:")
    for item in p["remove"]:
        size = f" ({size_words(item['bytes'])})" if item["bytes"] else ""
        lines.append(f"    - {item['path']}{size}")
    if p.get("settings") is not None:
        lines.append(f"    - its run settings: {Path(p['settings']['config']).name}"
                     + (", its presets and its saved tuning" if p["settings"].get("presets") or p["settings"].get("calibration") else ""))
    lines.append(f"  {size_words(p['bytes'])} of disk space" + (" came back." if applied else " comes back."))
    if p["kept"]:
        lines.append("  Kept:")
        for item in p["kept"]:
            lines.append(f"    - {item['path']}: {item['reason']}")
        lines.append("  " + SHARED_HINT)
    if p.get("leftover"):
        lines.append("  Left in the model's folder (your settings do not name them, so they stay): "
                     + ", ".join(Path(item).name for item in p["leftover"]))
    if applied and p.get("backup"):
        lines.append(f"  A copy of the settings is kept in {Path(p['backup']).name}.")
    if applied and p.get("failed"):
        lines.append("  Could not remove: " + "; ".join(p["failed"]))
    return "\n".join(lines)
