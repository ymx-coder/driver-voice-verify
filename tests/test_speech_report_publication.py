"""Exercise ordinary report publication without loading any speech model."""
from __future__ import annotations

import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_fixture_runner():
    def module(name, **values):
        result = types.ModuleType(name)
        result.__dict__.update(values)
        return result

    stubs = {
        "torch": module("torch", __version__="fixture", set_num_threads=lambda _: None),
        "driver_voice_verify": module("driver_voice_verify"),
        "driver_voice_verify.adapters": module(
            "driver_voice_verify.adapters", MockReviewLLMClient=lambda: object()
        ),
        "driver_voice_verify.config": module(
            "driver_voice_verify.config",
            get_settings=lambda: SimpleNamespace(segment_seconds=3, filter_threshold=0),
        ),
        "driver_voice_verify.evaluation": module("driver_voice_verify.evaluation"),
        "driver_voice_verify.evaluation.recordings": module(
            "driver_voice_verify.evaluation.recordings", _stats=lambda _: None
        ),
        "driver_voice_verify.evaluation.segments": module(
            "driver_voice_verify.evaluation.segments", FIXED_THRESHOLDS=(0, 1)
        ),
        "driver_voice_verify.verification": module(
            "driver_voice_verify.verification",
            DriverVoiceVerificationPipeline=lambda **_: SimpleNamespace(
                vad=SimpleNamespace(mode="silero_onnx"),
                campp=SimpleNamespace(mode="campp_onnx", encoder_id="fixture"),
            ),
            VoiceTemplateStore=lambda _: object(),
        ),
    }
    with patch.dict(sys.modules, stubs), patch.object(sys, "path", sys.path.copy()):
        run = runpy.run_path(str(ROOT / "scripts/benchmark_speech.py"))["run"]
    run.__globals__.update(
        load_plan=lambda _: ({}, [], {"zh": "fixture", "en": "fixture"}),
        measure=lambda *_: {"samples": 0},
        sample_composition=lambda _: {},
        report=lambda _: "fixture report",
    )
    return run


class ReportPublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wav = self.root / "wav"
        self.wav.mkdir()
        (self.wav / "speech_manifest.json").write_text("[]", encoding="utf-8")
        self.out = self.root / "out"
        self.run_report = load_fixture_runner()

    def assert_no_staging(self):
        self.assertEqual(list(self.root.glob(".speech_report_*")), [])

    def test_write_failure_allows_retry(self):
        for existing in (False, True):
            with self.subTest(existing=existing):
                self.out = self.root / f"output-{existing}"
                if existing:
                    self.out.mkdir()
                write = Path.write_text

                def fail(path, *args, _orig=write, **kwargs):
                    if path.name == "eval_report.md":
                        raise OSError("fixture write failure")
                    return _orig(path, *args, **kwargs)

                with (
                    patch.object(Path, "write_text", fail),
                    self.assertRaisesRegex(OSError, "fixture write failure"),
                ):
                    self.run_report(self.wav, self.out, 1)
                self.assertEqual(self.out.exists(), existing)
                if existing:
                    self.assertEqual(list(self.out.iterdir()), [])
                self.assert_no_staging()
                self.run_report(self.wav, self.out, 1)
                self.assertEqual(
                    sorted(p.name for p in self.out.iterdir()), ["eval_report.md", "metrics.json"]
                )

    def test_publish_failure_restores_empty_directory(self):
        self.out.mkdir()
        rename = Path.rename

        def fail(path, target):
            if Path(target) == self.out:
                raise OSError("fixture publication failure")
            return rename(path, target)

        with (
            patch.object(Path, "rename", fail),
            self.assertRaisesRegex(OSError, "fixture publication failure"),
        ):
            self.run_report(self.wav, self.out, 1)
        self.assertTrue(self.out.is_dir())
        self.assertEqual(list(self.out.iterdir()), [])
        self.assert_no_staging()
        self.run_report(self.wav, self.out, 1)
        self.assertEqual((self.out / "eval_report.md").read_text(encoding="utf-8"), "fixture report")

    def test_success_and_repeat_preserves_original_files(self):
        self.run_report(self.wav, self.out, 1)
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.assertEqual(set(before), {"metrics.json", "eval_report.md"})
        with self.assertRaises(FileExistsError):
            self.run_report(self.wav, self.out, 1)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, before)
        self.assert_no_staging()

    def test_report_render_failure_leaves_no_partial_output(self):
        def fail(_):
            raise ValueError("fixture render failure")

        self.run_report.__globals__["report"] = fail
        with self.assertRaisesRegex(ValueError, "fixture render failure"):
            self.run_report(self.wav, self.out, 1)
        self.assertFalse(self.out.exists())
        self.assert_no_staging()

    def test_nonempty_destination_at_publication_preserves_existing_work(self):
        def report(_):
            self.out.mkdir(exist_ok=True)
            (self.out / "previous.txt").write_text("prior result", encoding="utf-8")
            return "fixture report"

        self.run_report.__globals__["report"] = report
        with self.assertRaises(FileExistsError):
            self.run_report(self.wav, self.out, 1)
        self.assertEqual([p.name for p in self.out.iterdir()], ["previous.txt"])
        self.assertEqual((self.out / "previous.txt").read_text(encoding="utf-8"), "prior result")
        self.assert_no_staging()


if __name__ == "__main__":
    unittest.main(verbosity=2)
