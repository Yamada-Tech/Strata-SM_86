"""`START-HERE.bat --delete-model` (strata_control/models_delete.py): take one installed model off the disk - its own files
and its run settings.  A file another installed model uses stays, and a run that gets no yes only prints the plan."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from strata_control import models_delete  # noqa: E402


class FakeSetup:
    """The three things model_reset asks setup.py for (the same stand-in as test_model_reset.py)."""
    SETUP_KEYS = frozenset({"exe", "args", "cwd", "tokenizer", "model_name", "log", "lib_dirs", "port", "backend",
                            "env", "gpu", "host", "api_key", "vision", "args_written"})
    SETUP_ENV = frozenset({"STRATA_RESIDENT_PIN"})

    def __init__(self, calibration=None):
        self.store = {"calibration": dict(calibration or {})}

    def hardware_key(self, cfg):
        return "rtx|24GB|cpu|64GB|" + str(cfg.get("model_name"))

    def load_settings(self):
        return json.loads(json.dumps(self.store))

    def save_settings(self, s):
        self.store = json.loads(json.dumps(s))


Q4 = "qwen4-35b-a3b-ud-q4_k_xl"
Q8 = "qwen4-35b-a3b-ud-q8_k_xl"

#: what each file of the stand-in PC weighs, so the tests can name the bytes a delete gives back
SIZES = {"trunk40-UD-Q4_K_XL.gguf": 4000, "trunk40-UD-Q8_K_XL.gguf": 5000,
         "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": 3000,      # the download the trunk view was built from
         "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-view.gguf": 100,  # a prepared file of an older name
         "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf": 2000, "mmproj-BF16.gguf": 900,
         "Qwen4-35B-A3B-Loop.safetensors": 700, "expert-profile-40x256.bin": 100,
         "mtp-rt": 500, "mtp-rt-blk40": 400, "pack": 8}


def make_pc(root: Path):
    """Two Qwen4 quants installed from one data folder, laid out the way setup lays them out (this PC's own configs read
    the same shape).  Each quant has its own pack (`packs/<tag>`) and its own drafter runtime (`mtp-rt`, `mtp-rt-blk40`)
    in the family's model folder; shard 2 (the PLE table), the picture reader, the expert profile and the Loop adapter are
    ONE file for every quant; `<data>/mtp/rt` is fetched once for the whole data folder; and the picture program belongs to
    an installed engine component, outside the data folder.  None of those last four may go with one model."""
    data = root / "data"
    model_dir = data / "models" / "qwen4-35b-a3b"
    vision = root / "components" / "engine" / "0.1.77" / "strata-vision.exe"
    model_dir.mkdir(parents=True)
    vision.parent.mkdir(parents=True)
    vision.write_bytes(b"exe")
    for name, size in SIZES.items():
        if name in ("mtp-rt", "mtp-rt-blk40", "pack"):
            continue
        (model_dir / name).write_bytes(b"x" * size)
    for drafter in ("mtp-rt", "mtp-rt-blk40"):
        (model_dir / drafter).mkdir()
        (model_dir / drafter / "dense.bin").write_bytes(b"y" * SIZES[drafter])
    (data / "mtp" / "rt").mkdir(parents=True)
    (data / "mtp" / "rt" / "experts.bin").write_bytes(b"z" * 600)
    packs = {}
    for tag in (Q4, Q8):
        pack = data / "packs" / tag
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "native_experts.txt").write_bytes(b"pack")
        (pack / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        (pack / ".strata-prepared.json").write_text("{}", encoding="utf-8")
        packs[tag] = pack
    (model_dir / "trunk40-UD-Q4_K_XL.gguf.done").write_text("", encoding="utf-8")   # the finish mark of the trunk view

    def cfg(tag, trunk, drafter):
        pack = packs[tag]
        return {"exe": "component:engine/0.1.77/strata.exe", "port": 8080, "model_name": tag, "cwd": str(root),
                "tokenizer": str(pack / "tokenizer"),
                "args": ["--pack", str(pack), "--native", str(model_dir / trunk),
                         "--ple-gguf", str(model_dir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"),
                         "--expert-profile", str(model_dir / "expert-profile-40x256.bin"),
                         "--mtp", str(model_dir / drafter),
                         "--loop-adapter", str(model_dir / "Qwen4-35B-A3B-Loop.safetensors")],
                "qwen4_mtp": str(model_dir / drafter),
                "qwen4_loop": str(model_dir / "Qwen4-35B-A3B-Loop.safetensors"),
                "vision": {"exe": str(vision), "mmproj": str(model_dir / "mmproj-BF16.gguf"),
                           "model": str(model_dir / trunk), "gpu": False}}

    path4 = root / f"strata-{Q4}.json"
    path4.write_text(json.dumps(cfg(Q4, "trunk40-UD-Q4_K_XL.gguf", "mtp-rt")), encoding="utf-8")
    path8 = root / f"strata-{Q8}.json"
    path8.write_text(json.dumps(cfg(Q8, "trunk40-UD-Q8_K_XL.gguf", "mtp-rt-blk40")), encoding="utf-8")
    for suffix in (".log", ".shared-settings.json"):
        (root / f"strata-{Q4}{suffix}").write_text("x", encoding="utf-8")
    (root / f"run-{Q4}.bat").write_text("@echo off", encoding="utf-8")
    return data, path4, path8, model_dir, packs[Q4], vision


def plan_of(data: Path, path4: Path, path8: Path, **kw):
    return models_delete.plan(path4, data=data, configs=[path4, path8], setup_module=kw.pop("setup", FakeSetup()), **kw)


class Plan(unittest.TestCase):

    def test_the_plan_names_this_model_s_own_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, model_dir, pack, _vision = make_pc(root)
            p = plan_of(data, path4, path8)
            paths = {item["path"] for item in p["remove"]}
            self.assertIn(str(pack), paths)                                    # its pack, with its tokenizer inside
            self.assertIn(str(model_dir / "trunk40-UD-Q4_K_XL.gguf"), paths)   # the trunk view of its own quant
            self.assertIn(str(model_dir / "trunk40-UD-Q4_K_XL.gguf.done"), paths)   # its finish mark goes with it
            self.assertIn(str(model_dir / "mtp-rt"), paths)                    # the drafter built at install
            self.assertNotIn(str(model_dir / "mtp-rt-blk40"), paths)           # the other quant's drafter
            self.assertIn(str(model_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), paths)   # its own shard 1
            self.assertEqual(p["bytes"], models_delete.folder_bytes(pack) + SIZES["trunk40-UD-Q4_K_XL.gguf"]
                             + SIZES["mtp-rt"] + SIZES["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"])
            self.assertTrue(p["settings"])                                     # its run settings come with it

    def test_a_file_another_installed_model_uses_stays_with_its_reason(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, model_dir, _pack, vision = make_pc(root)
            p = plan_of(data, path4, path8)
            kept = {item["path"]: item["reason"] for item in p["kept"]}
            removed = {item["path"] for item in p["remove"]}
            shard2 = str(model_dir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")
            self.assertIn(shard2, kept)                                        # shard 2 (the PLE table): both read it
            self.assertIn(str(model_dir / "mmproj-BF16.gguf"), kept)           # the picture reader
            self.assertIn(str(model_dir / "Qwen4-35B-A3B-Loop.safetensors"), kept)   # Loop: one file for every quant
            self.assertIn(models_delete.SHARED_WORDS, kept[str(model_dir / "Qwen4-35B-A3B-Loop.safetensors")])
            self.assertIn(str(model_dir / "expert-profile-40x256.bin"), kept)  # written once for the family
            self.assertIn(str(vision), kept)                                   # a program of an engine component
            self.assertIn(models_delete.OUTSIDE_WORDS, kept[str(vision)])
            self.assertNotIn(str(model_dir / "trunk40-UD-Q8_K_XL.gguf"), removed)   # the other quant's trunk view
            self.assertNotIn(shard2, removed)

    def test_the_data_folder_s_draft_layer_is_the_data_folder_s_not_the_model_s(self):
        """`<data>/mtp/rt` is fetched once for a data folder (Qwen3.8-Flash-Next's `--mtp`), so a delete leaves it."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rt = root / "data" / "mtp" / "rt"
            rt.mkdir(parents=True)
            (rt / "experts.bin").write_bytes(b"z" * 600)
            path = root / "strata-qwen3.8-flash-next-iq3_s.json"
            path.write_text(json.dumps({"exe": "e", "model_name": "qwen3.8-flash-next-iq3_s",
                                        "args": ["--mtp", str(rt)]}), encoding="utf-8")
            p = models_delete.plan(path, data=root / "data", configs=[path], setup_module=FakeSetup())
            kept = {item["path"]: item["reason"] for item in p["kept"]}
            self.assertIn(models_delete.SHARED_MTP_WORDS, kept[str(rt)])
            self.assertEqual(p["remove"], [])
            self.assertTrue(rt.exists())

    def test_the_plan_of_the_only_install_keeps_the_shared_files_by_name(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, _path8, model_dir, _pack, _vision = make_pc(root)
            p = models_delete.plan(path4, data=data, configs=[path4], setup_module=FakeSetup())
            kept = {item["path"]: item["reason"] for item in p["kept"]}
            self.assertIn(models_delete.SHARED_NAME_WORDS, kept[str(model_dir / "mmproj-BF16.gguf")])
            self.assertIn(models_delete.SHARED_NAME_WORDS,
                          kept[str(model_dir / "Qwen4-35B-A3B-Loop.safetensors")])   # kept by name, with no second install
            self.assertIn(str(model_dir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"), kept)

    def test_a_file_of_its_own_name_the_settings_do_not_name_is_listed_as_left_over(self):
        """A prepared file of an older name (a trunk view of an install made before a naming change) is of this model, but
        its settings do not name it: it is LISTED, so the person sees what still holds space, and it stays."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, model_dir, _pack, _vision = make_pc(root)
            p = plan_of(data, path4, path8)
            leftover = [Path(item).name for item in p["leftover"]]
            self.assertIn("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-view.gguf", leftover)
            self.assertNotIn("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", leftover)   # its shard 1 is on the list to go
            self.assertNotIn("trunk40-UD-Q8_K_XL.gguf", leftover)                        # a name of the other quant
            self.assertNotIn("trunk40-UD-Q4_K_XL.gguf", leftover)                        # it is on the list to go

    def test_keep_files_asks_for_the_settings_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, _model_dir, _pack, _vision = make_pc(root)
            p = plan_of(data, path4, path8, keep_files=True)
            self.assertEqual(p["remove"], [])
            self.assertEqual(p["bytes"], 0)
            self.assertTrue(p["keep_files"])
            self.assertTrue(p["settings"])

    def test_a_custom_build_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            own = root / "my-models"
            own.mkdir()
            (own / "mine.gguf").write_bytes(b"x" * 100)
            path = root / "strata-my-build.json"
            path.write_text(json.dumps({"exe": "e", "args": ["--native", str(own / "mine.gguf")],
                                        "custom": True, "base_family": "inkling-2-mini", "base_model": "SQ-20"}),
                            encoding="utf-8")
            p = models_delete.plan(path, data=root / "data", configs=[path], setup_module=FakeSetup())
            self.assertEqual(p["remove"], [])
            self.assertIn("strata models remove", p["refused"])

    def test_the_name_matches_the_tag_the_model_name_and_the_size_alone(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"strata-{Q8}.json"
            cfg = {"model_name": Q8}
            for name in (Q8, "UD-Q8_K_XL", "ud-q8_k_xl", "qwen4-35b-a3b-ud-q8_k_xl"):
                self.assertTrue(models_delete.matches(name, path, cfg), name)
            self.assertFalse(models_delete.matches("UD-Q4_K_XL", path, cfg))
            self.assertFalse(models_delete.matches("", path, cfg))


class Apply(unittest.TestCase):

    def test_apply_removes_the_files_the_empty_folder_and_the_settings(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, model_dir, pack, vision = make_pc(root)
            pack_bytes = models_delete.folder_bytes(pack)          # what its pack weighs before it goes
            out = models_delete.apply(path4, data=data, configs=[path4, path8], setup_module=FakeSetup())
            self.assertFalse(pack.exists())                                       # its pack, with its tokenizer
            self.assertFalse((model_dir / "trunk40-UD-Q4_K_XL.gguf").exists())
            self.assertFalse((model_dir / "trunk40-UD-Q4_K_XL.gguf.done").exists())
            self.assertFalse((model_dir / "mtp-rt").exists())
            self.assertTrue((model_dir / "mtp-rt-blk40").exists())                # the other quant's drafter
            self.assertFalse(path4.exists())                                      # its run config,
            self.assertFalse((root / f"strata-{Q4}.log").exists())                # with its log,
            self.assertFalse((root / f"strata-{Q4}.shared-settings.json").exists())
            self.assertFalse((root / f"run-{Q4}.bat").exists())                   # and its start script
            self.assertTrue(any(p.name.startswith(f"strata-{Q4}.json.reset-") for p in root.iterdir()))   # a copy is kept
            self.assertTrue((model_dir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf").exists())  # shared: stays
            self.assertTrue((model_dir / "mmproj-BF16.gguf").exists())
            self.assertTrue((model_dir / "Qwen4-35B-A3B-Loop.safetensors").exists())
            self.assertTrue((model_dir / "expert-profile-40x256.bin").exists())
            self.assertTrue((model_dir / "trunk40-UD-Q8_K_XL.gguf").exists())     # the other quant's files
            self.assertFalse((model_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").exists())  # its own download
            self.assertTrue((model_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-view.gguf").exists())   # left over
            self.assertTrue(model_dir.exists())                                   # the family folder holds the other quant
            self.assertTrue((data / "mtp" / "rt" / "experts.bin").exists())
            self.assertTrue(vision.exists())
            self.assertTrue(path8.exists())
            self.assertEqual(out["freed"], pack_bytes + SIZES["trunk40-UD-Q4_K_XL.gguf"] + SIZES["mtp-rt"]
                             + SIZES["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"])
            self.assertEqual(out["failed"], [])

    def test_apply_of_the_settings_only_leaves_every_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, model_dir, pack, _vision = make_pc(root)
            out = models_delete.apply(path4, data=data, configs=[path4, path8], keep_files=True, setup_module=FakeSetup())
            self.assertTrue(pack.exists())
            self.assertTrue((model_dir / "trunk40-UD-Q4_K_XL.gguf").exists())
            self.assertFalse(path4.exists())
            self.assertEqual(out["freed"], 0)

    def test_a_model_folder_that_is_empty_afterwards_goes_with_it(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            own = root / "data" / "models" / "solo"
            own.mkdir(parents=True)
            (own / "solo.gguf").write_bytes(b"x" * 10)
            path = root / "strata-solo.json"
            path.write_text(json.dumps({"exe": "e", "args": ["--native", str(own / "solo.gguf")]}), encoding="utf-8")
            models_delete.apply(path, data=root / "data", configs=[path], setup_module=FakeSetup())
            self.assertFalse(own.exists())
            self.assertTrue((root / "data" / "models").exists())    # the library itself stays for the next install

    def test_a_folder_that_cannot_go_is_listed_and_the_rest_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, model_dir, _pack, _vision = make_pc(root)
            real = shutil.rmtree

            def stuck(path, *a, **k):
                if Path(path).name == "mtp-rt":
                    raise PermissionError(13, "Permission denied")
                return real(path, *a, **k)

            with mock.patch.object(models_delete.shutil, "rmtree", stuck):
                out = models_delete.apply(path4, data=data, configs=[path4, path8], setup_module=FakeSetup())
            self.assertTrue((model_dir / "mtp-rt").exists())
            self.assertTrue(any("mtp-rt" in line for line in out["failed"]), out["failed"])
            self.assertFalse((model_dir / "trunk40-UD-Q4_K_XL.gguf").exists())     # the rest went on
            self.assertFalse(path4.exists())


class Words(unittest.TestCase):

    def test_the_serving_sentence_names_the_way_to_stop_and_says_nothing_was_deleted(self):
        line = models_delete.serving_words([{"profile": "launch-ud-q8_k_xl", "state": "serving"}])
        self.assertIn("launch-ud-q8_k_xl", line)
        self.assertIn("strata launch --stop", line)
        self.assertIn("Nothing was deleted.", line)

    def test_the_words_list_what_stays_and_the_space(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, model_dir, _pack, _vision = make_pc(root)
            text = models_delete.words(plan_of(data, path4, path8))
            self.assertIn("This would remove", text)
            self.assertIn("of disk space", text)
            self.assertIn("Kept:", text)
            self.assertIn("mmproj-BF16.gguf", text)
            self.assertIn("Shard 2, the picture reader", text)
            self.assertIn("Left in the model", text)


class SetupEntry(unittest.TestCase):
    """setup.delete_model_step: the plan asks, a serving engine is refused, and `--yes` alone names nothing."""

    def _run(self, data, configs, argv, *, serving=(), answer="no", yes=False):
        asked: list = []

        def fake_ask(question, choices, default, _yes, shown=None):
            asked.append(question)
            return answer

        with mock.patch.object(setup, "data_folder_in_place", lambda: (data, [])), \
                mock.patch.object(setup, "deletable_configs", lambda: list(configs)), \
                mock.patch.object(setup, "ask", fake_ask), \
                mock.patch("strata_control.updater.serving_now", lambda: list(serving)):
            code = setup.delete_model_step(argparse.Namespace(delete_model=argv, yes=yes, keep_files=False))
        return code, asked

    def test_a_run_that_gets_no_yes_deletes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, _model_dir, pack, _vision = make_pc(root)
            code, asked = self._run(data, [path4, path8], Q4)
            self.assertEqual(code, 0)
            self.assertTrue(path4.exists())
            self.assertTrue(pack.exists())
            self.assertIn("Delete it?", asked)

    def test_yes_and_a_name_deletes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, _model_dir, pack, _vision = make_pc(root)
            code, asked = self._run(data, [path4, path8], "UD-Q4_K_XL", yes=True)
            self.assertEqual(code, 0)
            self.assertEqual(asked, [])                       # a name and --yes is the whole yes: no question
            self.assertFalse(path4.exists())
            self.assertFalse(pack.exists())
            self.assertTrue(path8.exists())

    def test_yes_without_a_name_names_no_model_and_deletes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, _model_dir, pack, _vision = make_pc(root)
            code, _asked = self._run(data, [path4, path8], "", yes=True)
            self.assertEqual(code, 1)
            self.assertTrue(path4.exists())
            self.assertTrue(pack.exists())

    def test_a_serving_engine_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, _model_dir, pack, _vision = make_pc(root)
            code, asked = self._run(data, [path4, path8], Q4, serving=[{"profile": "launch-q4", "state": "serving"}],
                                    answer="yes", yes=True)
            self.assertEqual(code, 1)
            self.assertEqual(asked, [])                       # the serving sentence, no question
            self.assertTrue(path4.exists())
            self.assertTrue(pack.exists())

    def test_an_unknown_name_is_said_and_nothing_happens(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, path4, path8, _model_dir, pack, _vision = make_pc(root)
            code, _asked = self._run(data, [path4, path8], "no-such-model")
            self.assertEqual(code, 1)
            self.assertTrue(path4.exists())
