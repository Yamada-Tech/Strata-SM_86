"""The uncensored choice of a Qwen4-35B-A3B install (0.2.29, the owner): the setup ASKS for it, so it is not something
you have to know a flag for, and the answer is kept in the run config's own engine arguments.

The vector is the fork's own 0.3 MB file (`qwen4_family.CVEC_FILE`, from `alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF`): the
engine reads it while the model runs (`--control-vector-scaled FILE:1.0 --cvec-mode project
--control-vector-layer-range 1 39`); nothing is edited in the model's weights.  The rules this file pins:

* a setup that asks questions is asked (like Loop and Context); `--uncensored on|off` decides without asking;
* a run that asks nobody (the app, `strata launch`, `--yes`) keeps what an earlier config of the same model had, and is
  otherwise off - a fresh install takes the same path as the last release;
* a model published without its refusals already (uncensored / abliterated / OBLITERATED) is not asked: there is nothing to remove;
* the file is downloaded once (the data folder's `control/` folder) and reused by every model of that folder;
* an engine program that takes no control vector (the standalone `strata-q4-lite`, a Mac: `qwen4_family.CVEC_READY`) never
  gets the flags, at install and at every start;
* a vector file that is gone leaves the model running WITH its refusals and says so once - never a failed start.

    python -m pytest tools/test_qwen4_uncensored.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import test_setup_qwen4 as T  # noqa: E402
from serve import qwen4_kind as K  # noqa: E402
from strata_control import qwen4_family as F, user_args  # noqa: E402

BLOB = b"GGUF\x00" + b"cvec" * 40                            # the fixture vector: a few bytes instead of 321,376
SHA = hashlib.sha256(BLOB).hexdigest()
OLD = "C:/elsewhere/" + F.CVEC_FILE                          # a vector an earlier config of this model named


def ns(**kw) -> argparse.Namespace:
    base = dict(uncensored=None, loop=None, mtp=None, effort=None, thinking=None, ple=None, vision=None,
                gguf_dir=None, models_dir=None, model=None, context=None, yes=True)
    base.update(kw)
    return argparse.Namespace(**base)


def pinned():
    """The vector's pin set to the fixture bytes, so a fake download of a few bytes passes the check."""
    return mock.patch.multiple(F, CVEC_SIZE=len(BLOB), CVEC_SHA256=SHA)


def fake_download(url, dst, what=None, **kw):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(BLOB)


class Choice(unittest.TestCase):
    """setup.qwen4_uncensored_choice: the decision alone, with no install around it."""

    def run_choice(self, a, *, build="UD-Q8_K_XL", backend="cuda", previous=None, answer=None, fetch=...):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            asked = []

            def fake_ask(question, choices, default, yes, shown=None):
                if yes:                                             # setup.ask's own rule: --yes never asks (no prompt, no line)
                    return default
                asked.append((question, default, shown))
                return answer if answer is not None else default

            patches = dict(ask=fake_ask, say=lambda *x, **y: None, warn=lambda t="", *x: None, download=fake_download,
                           data_folder_in_place=lambda: (data, []))
            if fetch is not ...:
                patches["qwen4_cvec_fetch"] = fetch
            with mock.patch.multiple(setup, **patches), pinned():
                got = setup.qwen4_uncensored_choice(a, build, backend, data, None, previous=previous)
            return got, asked, a, data

    def test_on_is_on_and_the_file_is_taken_to_the_data_folder(self):
        got, asked, a, data = self.run_choice(ns(uncensored="on"))
        self.assertEqual(got, str(setup.qwen4_cvec_folder(data) / F.CVEC_FILE))
        self.assertFalse(asked, "a word on the command line is not asked")
        self.assertIs(a._qwen4_cvec_state, True)

    def test_off_is_off(self):
        got, asked, a, _ = self.run_choice(ns(uncensored="off"))
        self.assertIsNone(got)
        self.assertFalse(asked)
        self.assertIs(a._qwen4_cvec_state, False)

    def test_a_run_that_asks_is_asked_with_the_earlier_answer_as_the_default(self):
        for answer, want in (("on", True), ("off", False)):
            with self.subTest(answer=answer):
                got, asked, a, _ = self.run_choice(ns(yes=False), answer=answer, previous=OLD)
                self.assertEqual(len(asked), 1, asked)
                self.assertIn("Uncensored?", asked[0][0])
                self.assertEqual(asked[0][1:], ("on", "on"), "an earlier On is the default, and is shown as such")
                self.assertEqual((got is not None), want)
                self.assertIs(a._qwen4_cvec_state, want)
                self.assertEqual(a.uncensored, answer, "the answer is remembered for the steps that follow")

    def test_a_run_that_asks_nobody_keeps_an_earlier_On_and_otherwise_stays_off(self):
        for previous, want in ((OLD, True), (None, False)):
            with self.subTest(previous=previous):
                got, asked, a, _ = self.run_choice(ns(uncensored=None, yes=True), previous=previous,
                                                   fetch=lambda *x, **y: Path(previous) if previous else None)
                self.assertFalse(asked, "--yes (the app, strata launch) asks nobody")
                self.assertEqual(Path(str(got)) if got else None, Path(previous) if previous else None,
                                 "an earlier install keeps its answer; a new install has none")
                self.assertIs(a._qwen4_cvec_state, want)

    def test_a_model_published_without_its_refusals_is_not_asked(self):
        for name in ("hf:TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF", "hf:some/uncensored-repo", "hf:x/abliterated"):
            with self.subTest(name=name):
                got, asked, a, _ = self.run_choice(ns(yes=False), build=name, previous=OLD)
                self.assertIsNone(got, name)
                self.assertFalse(asked, name)
                self.assertIsNone(a._qwen4_cvec_state, "nobody decided: what an earlier config had is kept")

    def test_a_build_whose_engine_takes_no_vector_is_off_with_one_warning(self):
        said = []
        for build, backend in (("Compact", "cuda"), ("Balanced", "hip"), ("UD-Q4_K_XL", "metal"), ("UD-Q8_K_XL", "metal")):
            with self.subTest(build=build, backend=backend):
                with mock.patch.object(setup, "warn", side_effect=lambda t="", *x: said.append(t)), \
                        mock.patch.object(setup, "say", lambda *x, **y: None), \
                        mock.patch.object(setup, "ask", lambda *x, **y: "on"), pinned():
                    got = setup.qwen4_uncensored_choice(ns(uncensored="on"), build, backend, Path("."), None)
                self.assertIsNone(got, (build, backend))
        self.assertEqual(said, [F.cvec_coming_note(b, be) for b, be in (("Compact", "cuda"), ("Balanced", "hip"),
                                                                       ("UD-Q4_K_XL", "metal"), ("UD-Q8_K_XL", "metal"))])

    def test_a_file_that_cannot_be_fetched_is_off(self):
        got, asked, a, _ = self.run_choice(ns(uncensored="on"), fetch=lambda *x, **y: None)
        self.assertIsNone(got)
        self.assertFalse(asked)
        self.assertIs(a._qwen4_cvec_state, False)

    def test_the_previous_answer_comes_from_the_run_config_of_the_same_model(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-qwen4-35b-a3b-ud-q8_k_xl.json"
            path.write_text(json.dumps({"args": ["--native", "t.gguf"] + F.cvec_engine_args("C:/data/control/" + F.CVEC_FILE)}),
                            encoding="utf-8")
            self.assertEqual(setup.qwen4_cvec_previous(ns(), path), "C:/data/control/" + F.CVEC_FILE)
            path.write_text("{}", encoding="utf-8")
            self.assertIsNone(setup.qwen4_cvec_previous(ns(), path))
            self.assertIsNone(setup.qwen4_cvec_previous(ns(), Path(d) / "gone.json"))


class Fetch(unittest.TestCase):
    """setup.qwen4_cvec_fetch: one small download, checked against the pin, then used again by every model."""

    def test_it_is_downloaded_once_per_data_folder(self):
        seen = []

        def record(url, dst, what=None, **kw):
            seen.append(url)
            fake_download(url, dst, what, **kw)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "download", record), \
                mock.patch.object(setup, "say", lambda *x, **y: None), mock.patch.object(setup, "ok", lambda t="": None), pinned():
            data = Path(d)
            first = setup.qwen4_cvec_fetch(ns(), data)
            self.assertEqual(seen, [F.cvec_url(setup.hf_endpoint())])
            self.assertEqual(setup.qwen4_cvec_fetch(ns(), data), first)
            self.assertEqual(len(seen), 1, "the file of the data folder is used again, never fetched twice")
            self.assertEqual(Path(first).stat().st_size, len(BLOB))
            self.assertEqual(setup.qwen4_cvec_folder(data).name, F.CVEC_DIR)
            # a file that is there but is not the pinned one is not taken (the download is asked for again)
            (setup.qwen4_cvec_folder(data) / F.CVEC_FILE).write_bytes(b"short")
            (setup.qwen4_cvec_folder(data) / (F.CVEC_FILE + ".done")).unlink(missing_ok=True)
            self.assertNotEqual(setup.qwen4_cvec_fetch(ns(), data), None)
            self.assertEqual(len(seen), 2)


class Install(unittest.TestCase):
    """A real Qwen4 GGUF install (tools/test_setup_qwen4.py's harness, the outside world replaced): what lands in the run config."""

    def run_install(self, **kw):
        with pinned():
            return T.GgufBuild().run_install(model="UD-Q8_K_XL", **kw)

    def test_off_is_the_default_and_writes_nothing(self):
        rc, w, says, ran, downloaded, root = self.run_install()
        self.assertEqual(rc, 0)
        self.assertIsNone(F.cvec_of_args(w["cfg"]["args"]))
        self.assertFalse([u for u in downloaded if F.CVEC_FILE in str(u)], "the vector is not downloaded when it is off")

    def test_on_writes_the_engine_s_flags_and_downloads_the_vector_once(self):
        rc, w, says, ran, downloaded, root = self.run_install(uncensored="on")
        self.assertEqual(rc, 0)
        args = w["cfg"]["args"]
        self.assertEqual(args[args.index(F.ENGINE_CVEC_FILE_FLAG) + 1], str(root / "data" / "control" / F.CVEC_FILE) + ":1.0")
        self.assertEqual(args[args.index(F.ENGINE_CVEC_RANGE_FLAG) + 1:], ["1", "39"])
        self.assertEqual(args.count(F.ENGINE_CVEC_MODE_FLAG), 1)
        self.assertEqual([u for u in downloaded if F.CVEC_FILE in str(u)], [F.cvec_url(setup.hf_endpoint())])
        self.assertTrue(any("Uncensored: on" in s for s in says), says)

    def test_an_interactive_run_is_asked_and_answering_off_writes_nothing(self):
        asked = []

        def fake_ask(question, choices, default, yes, shown=None):
            asked.append(question)
            return "off" if question.startswith("Uncensored?") else default
        with mock.patch.object(setup, "ask", fake_ask), pinned():
            rc, w, says, ran, downloaded, root = T.GgufBuild().run_install(model="UD-Q8_K_XL", yes=False)
        self.assertEqual(rc, 0)
        self.assertTrue([q for q in asked if q.startswith("Uncensored?")], asked)
        self.assertIsNone(F.cvec_of_args(w["cfg"]["args"]))
        self.assertFalse([u for u in downloaded if F.CVEC_FILE in str(u)])
        self.assertTrue(any("Uncensored: off" in s for s in says), says)

    def test_a_model_published_without_its_refusals_is_not_asked(self):
        asked = []

        def fake_ask(question, choices, default, yes, shown=None):
            asked.append(question)
            return default
        with mock.patch.object(setup, "ask", fake_ask), mock.patch.object(F, "looks_uncensored", lambda name: True), pinned():
            rc, w, says, ran, downloaded, root = T.GgufBuild().run_install(model="UD-Q8_K_XL", yes=False)
        self.assertEqual(rc, 0)
        self.assertFalse([q for q in asked if q.startswith("Uncensored?")], asked)
        self.assertIsNone(F.cvec_of_args(w["cfg"]["args"]))
        self.assertTrue(any("published without its refusals" in s for s in says), says)

    def test_an_engine_that_takes_no_vector_gets_no_flags_even_when_asked_for(self):
        rc, w, says, ran, downloaded, root = self.run_install(uncensored="on", backend_name="metal", mtp_here=True)
        self.assertEqual(rc, 0)
        self.assertIsNone(F.cvec_of_args(w["cfg"]["args"]))
        self.assertTrue(any("is not in the engine" in s for s in says), says)

    def test_an_off_run_strips_the_flags_of_an_earlier_config(self):
        """The `after_carry` of the same install: carry_over keeps every key setup does not write, so a run that says Off
        has to take the old vector's flags out of "args" and "user_args" (test_qwen4_off_stale.py's rule, for this choice)."""
        rc, w, says, ran, downloaded, root = self.run_install(uncensored="on")
        old = copy.deepcopy(w["cfg"])
        old["user_args"] = [F.ENGINE_CVEC_FILE_FLAG, "C:/hand/mine.gguf:1.0", F.ENGINE_CVEC_MODE_FLAG, "project",
                            F.ENGINE_CVEC_RANGE_FLAG, "4", "44"]
        for kw in ({"uncensored": "off"}, {"uncensored": "on", "backend_name": "metal", "mtp_here": True}, {}):
            with self.subTest(**kw):
                cleaners = []
                real = setup.qwen4_off_cleaner
                with mock.patch.object(setup, "qwen4_off_cleaner",
                                       side_effect=lambda a, loop_on, cvec_on=None: cleaners.append(real(a, loop_on, cvec_on)) or cleaners[-1]):
                    rc2, w2, *_ = self.run_install(**kw)
                self.assertEqual(rc2, 0)
                new = copy.deepcopy(w2["cfg"])
                setup.carry_over(copy.deepcopy(old), new, [])
                cleaners[-1](new)
                if kw == {}:                    # nothing said and no earlier config to read: the cleaner's own rule is to strip nothing,
                    clean = setup.qwen4_off_cleaner(ns(), False, None)      # so a vector wired in by hand survives a plain re-setup
                    kept = copy.deepcopy(old)
                    clean(kept)
                    self.assertIn(F.ENGINE_CVEC_FILE_FLAG, kept["args"])
                    self.assertIn(F.ENGINE_CVEC_FILE_FLAG, kept[user_args.USER_KEY])
                    continue
                for key in ("args", user_args.USER_KEY):
                    for flag in F.ALL_CVEC_FLAGS:
                        self.assertNotIn(flag, new.get(key) or [], (kw, key, flag))


class Start(unittest.TestCase):
    """serve (serve/qwen4_kind.py): a start reads the vector from the config's own arguments; one it cannot use never ends the start."""

    def cfg(self, *, cvec="C:/data/control/" + F.CVEC_FILE, model_name="qwen4-35b-a3b-ud-q8_k_xl", backend="cuda"):
        args = ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf"]
        if cvec:
            args += F.cvec_engine_args(cvec)
        return {"arch": F.ARCH, "model_name": model_name, "args": args, "backend": backend}

    def start(self, cfg, *, announce=False):
        return K.extra_args(cfg, list(cfg["args"]), None, announce=announce)

    def test_the_flags_of_an_existing_vector_reach_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / F.CVEC_FILE
            p.write_bytes(BLOB)
            args = self.start(self.cfg(cvec=str(p)))
        self.assertIn(F.ENGINE_CVEC_FILE_FLAG, args)
        self.assertEqual(args[args.index(F.ENGINE_CVEC_RANGE_FLAG) + 1:], ["1", "39"])

    def test_a_vector_that_is_gone_leaves_the_refusals_in_and_says_it(self):
        with mock.patch("builtins.print") as pr:
            args = self.start(self.cfg(cvec="C:/gone/" + F.CVEC_FILE), announce=True)
        for flag in F.ALL_CVEC_FLAGS:
            self.assertNotIn(flag, args)
        self.assertNotIn("39", args)                # the range's two values go with the option: no stray number is left
        self.assertTrue(any("starts with its refusals" in str(c) for c in pr.call_args_list))

    def test_a_build_whose_engine_takes_no_vector_loses_the_flags_at_every_start(self):
        for model_name, backend in (("qwen4-35b-a3b-compact", "cuda"), ("qwen4-35b-a3b-ud-q4_k_xl", "metal")):
            with self.subTest(model_name=model_name, backend=backend):
                with mock.patch("builtins.print") as pr:
                    args = self.start(self.cfg(model_name=model_name, backend=backend), announce=True)
                for flag in F.ALL_CVEC_FLAGS:
                    self.assertNotIn(flag, args)
                self.assertTrue(any("do not take the control vector" in str(c) for c in pr.call_args_list),
                                [str(c) for c in pr.call_args_list])

    def test_a_config_with_nothing_of_it_starts_unchanged(self):
        cfg = self.cfg(cvec=None)
        self.assertEqual(self.start(cfg), cfg["args"])

    def test_the_family_s_engine_arguments_carry_the_vector_only_when_given(self):
        base = F.gguf_engine_args("t.gguf", "p.gguf", ctx=32768)
        self.assertFalse([a for a in base if a in F.ALL_CVEC_FLAGS])
        on = F.gguf_engine_args("t.gguf", "p.gguf", ctx=32768, cvec="C:/x/" + F.CVEC_FILE)
        self.assertEqual(on[len(base):], F.cvec_engine_args("C:/x/" + F.CVEC_FILE))


if __name__ == "__main__":
    unittest.main()
