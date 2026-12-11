"""Tests for the model configs setup.py lists: the server keeps a config's Chat settings next to it as
`strata-<model>.shared-settings.json`, which matches the configs' own `strata-*.json` but is not one (no exe, no
args), so the start menu and the "set up like the last one" lookup must leave it out.

The other half: an `--model hf:<owner>/<repo>` install whose name carries a "/" wrote its config into a folder
(strata-<owner>/<repo>.json). The start of an installed model reads this folder's strata-*.json, so that PC asked for
the model again on every run; move_slash_configs brings such an install back to one file.

    python -m unittest tools.test_setup_configs
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402


def quiet(fn, *args, **kw):
    """Run one setup call with its printed text captured (as tools/test_setup_choices does)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()

CONFIG = {"exe": "engine/strata.exe", "args": ["--max-context", "131072"]}
SHARED = {"reasoning_effort": "high", "temperature": 0.6}


def write(folder: Path, name: str, data: dict) -> Path:
    path = folder / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class ModelConfigs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.config = write(self.dir, "strata-iq3_s.json", CONFIG)
        self.shared = write(self.dir, "strata-iq3_s.shared-settings.json", SHARED)
        # previous_config also looks into the Strata folders next to this checkout: keep the real ones out
        patch = mock.patch.object(setup, "other_installs", return_value=[])
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_start_menu_lists_the_config_but_not_its_shared_settings(self):
        with mock.patch.object(setup, "ROOT", self.dir):
            self.assertEqual(setup.installed_configs(), [self.config])

    def test_the_last_config_of_another_install_is_never_its_shared_settings(self):
        # the shared settings are written after the config (the first time Chat settings are saved), so they are
        # the newest strata-*.json there
        later = self.config.stat().st_mtime + 60
        os.utime(self.shared, (later, later))
        self.assertEqual(setup.previous_config([self.dir], {}), self.config)

    def test_a_folder_with_only_shared_settings_has_no_config(self):
        self.config.unlink()
        with mock.patch.object(setup, "ROOT", self.dir):
            self.assertEqual(setup.installed_configs(), [])
        self.assertIsNone(setup.previous_config([self.dir], {}))


class SlashRepositoryConfigs(unittest.TestCase):
    """`--model hf:owner/repo` names a model with a "/". A tag with it wrote the run config, its log and its start
    script into a folder, and installed_configs found nothing there: the next START-HERE.bat started the model
    selection again instead of starting it (the owner's PC, 2026-12-11)."""

    OLD_TAG = "qwen4-35b-a3b-TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF"
    KEY = "qwen4-35b-a3b-thebi11iona1re-qwen4-35b-a3b-obliterated-looped-q4_k_m-gguf"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        # an install as the "/" wrote it: the config in a folder, its log beside it, the start script in a run- folder
        folder = self.dir / ("strata-" + self.OLD_TAG.split("/")[0])
        folder.mkdir()
        name = self.OLD_TAG.split("/")[1].lower()
        self.old = folder / f"{name}.json"
        self.old.write_text(json.dumps({**CONFIG, "model_name": self.KEY,
                                        "log": str(folder / f"{name}.log")}), encoding="utf-8")
        (folder / f"{name}.log").write_text("old log", encoding="utf-8")
        (folder / f"{name}.shared-settings.json").write_text(json.dumps(SHARED), encoding="utf-8")
        # write_run_script("run-" + tag + ".bat") with the same "/": the start script landed in a folder of its own too
        runfolder = self.dir / ("run-" + self.OLD_TAG.split("/")[0].lower())
        runfolder.mkdir()
        (runfolder / f"{name}.bat").write_bytes(b"@echo off\r\n")
        self.new = self.dir / f"strata-{self.KEY}.json"

    def listed(self):
        with mock.patch.object(setup, "ROOT", self.dir):
            return setup.installed_configs()

    def test_an_installed_model_with_a_slash_in_its_name_is_found_after_the_move(self):
        self.assertEqual(self.listed(), [self.new])                       # no question: a plain start sees the model now
        self.assertFalse(list(self.new.parent.glob("strata-*/*")))        # nothing is left in the folder
        self.assertFalse((self.dir / ("run-" + self.OLD_TAG.split("/")[0].lower())).exists())
        cfg = json.loads(self.new.read_text(encoding="utf-8"))
        self.assertEqual(cfg["log"], str(self.dir / f"strata-{self.KEY}.log"))   # the log follows the new name
        self.assertEqual((self.dir / f"strata-{self.KEY}.log").read_text(encoding="utf-8"), "old log")
        self.assertEqual(json.loads((self.dir / f"strata-{self.KEY}.shared-settings.json").read_text(encoding="utf-8")), SHARED)
        self.assertTrue((self.dir / f"run-{self.KEY}.bat").is_file())     # the start script of the model moves too

    def test_the_move_happens_once_and_never_touches_a_config_that_is_already_right(self):
        first = self.listed()
        (self.dir / "strata-iq3_xxs.json").write_text(json.dumps(CONFIG), encoding="utf-8")
        self.assertEqual([p.name for p in self.listed()],
                         ["strata-iq3_xxs.json", f"strata-{self.KEY}.json"])
        self.assertEqual(self.listed(), [self.dir / "strata-iq3_xxs.json", self.new])   # the second model first: it is the newer file

    def test_a_foreign_folder_is_left_as_it_is(self):
        other = self.dir / "strata-my-own-notes"
        other.mkdir()
        (other / "shopping.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
        self.assertEqual(self.listed(), [self.new])
        self.assertTrue((other / "shopping.json").is_file())              # not a run config: nothing moves, the folder stays

    def test_the_new_install_writes_the_same_one_file_name(self):
        """The tag of an external repository carries the model's file-safe key (qwen4_family.external_key), so a fresh
        install never writes into a folder: it writes the one file the move above brings an older install to."""
        key = setup.qwen4_family.external_key("TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF")
        self.assertNotIn("/", key)
        self.assertEqual(key, self.KEY)


class TwoInstalledModels(unittest.TestCase):
    """The other half of what a finished setup is for: a plain START-HERE.bat with one installed model starts it without a
    question, and with two or more it asks which one (the models stay installed; nothing is set up again)."""

    def run_main(self, configs, answer=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        paths = []
        for name, model in configs:
            p = Path(tmp.name) / f"strata-{name}.json"
            p.write_text(json.dumps({"exe": "x", "args": ["--max-context", "8192"], "model_name": model}), encoding="utf-8")
            paths.append(p)
        started, asked = [], []
        answers = [] if answer is None else [answer]

        def fake_input(prompt=""):
            asked.append(prompt)
            return answers.pop(0) if answers else ""

        with mock.patch.object(sys, "argv", ["setup.py"]), \
                mock.patch.object(setup, "installed_configs", lambda: paths), \
                mock.patch.object(setup, "update_installed_engine", lambda *a, **k: None), \
                mock.patch.object(setup, "start", lambda c, *a, **k: started.append(c.name) or 0), \
                mock.patch.object(setup, "data_folder_in_place", lambda: (Path(tmp.name), [])), \
                mock.patch("builtins.input", fake_input):
            code, out = quiet(setup.main)
        return code, out, started, asked

    def test_one_installed_model_starts_without_a_question(self):
        code, out, started, asked = self.run_main([("q2_0", "qwen3.8-flash-next-q2_0")])
        self.assertEqual((code, started, asked), (0, ["strata-q2_0.json"], []))

    def test_two_installed_models_are_listed_and_the_answer_starts_that_one(self):
        code, out, started, asked = self.run_main([("q2_0", "qwen3.8-flash-next-q2_0"),
                                                   ("ud-iq4_xs", "qwen3.8-flash-next-unsloth-ud-iq4_xs")], answer="2")
        self.assertEqual((code, started), (0, ["strata-ud-iq4_xs.json"]))
        self.assertIn("Which one?", " ".join(asked))
        self.assertIn("qwen3.8-flash-next-q2_0", out)
        self.assertIn("qwen3.8-flash-next-unsloth-ud-iq4_xs", out)
        self.assertIn("install another model", out)              # the last line of the menu: setup as before

    def test_enter_takes_the_first_of_the_list(self):
        """installed_configs lists the newest config first, so the menu's first line - and what Enter takes - is the model
        this PC used last; setup asks, it never moves the person's working model by itself."""
        code, out, started, asked = self.run_main([("q2_0", "qwen3.8-flash-next-q2_0"),
                                                   ("ud-iq4_xs", "qwen3.8-flash-next-unsloth-ud-iq4_xs")], answer="")
        self.assertEqual((code, started), (0, ["strata-q2_0.json"]))                          # the menu's default is the first
        self.assertIn("Which one?", " ".join(asked))


if __name__ == "__main__":
    unittest.main()
