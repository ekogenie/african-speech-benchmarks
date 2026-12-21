"""Local adapter smoke tests using disposable silence, without a speech service."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import benchmark
import recordings


def wav_data(samples, channels=1):
    sink = io.BytesIO()
    with wave.open(sink, "wb") as f:
        f.setparams((channels, 2, 16000, 0, "NONE", ""))
        f.writeframes(samples)
    return sink.getvalue()


def cli(*arguments, ok=True):
    result = subprocess.run([sys.executable, str(Path(recordings.__file__)), *arguments],
                            capture_output=True, text=True, timeout=20)
    if bool(result.returncode) == ok:
        raise AssertionError(result.stderr or result.stdout)
    return result.stdout if ok else result.stderr


class LocalRecordings(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.manifest = self.folder / "manifest.jsonl"
        self.lock = self.folder / "manifest.lock.json"
        self.output = self.folder / "runs" / "demo.jsonl"
        self.audio = self.folder / "audio" / "hidden title.wav"
        self.audio.parent.mkdir()
        self.audio.write_bytes(wav_data(bytes(1600)))
        self.ref = dict(id="clip-1", reference_source="human", reference="ẹ wá jẹun", country="NG",
                        language="yo", category="scripted", audio="audio/hidden title.wav")
        self.write_refs(self.ref)

    def write_refs(self, *rows):
        self.manifest.write_bytes(b"".join(recordings.encoded(r) for r in rows))

    def freeze(self):
        return recordings.dataset(self.manifest, freeze=True)

    def add_short_clip(self):
        self.audio.with_name("other.wav").write_bytes(wav_data(bytes(800)))
        self.write_refs(dict(self.ref, test="long"),
                        dict(self.ref, id="clip-2", reference="jẹun", test="short", audio="audio/other.wav"))

    def test_cli_smoke_and_rescore(self):
        self.add_short_clip()
        stub = self.folder / "stub.py"
        stub.write_text(
            "import sys, wave\n"
            "from pathlib import Path\n"
            "assert len(sys.argv) == 3 and sys.argv[1] == 'x && echo no'\n"
            "assert Path(sys.argv[2]).name == 'clip.wav' and not sys.stdin.read()\n"
            "with wave.open(sys.argv[2]) as wav:\n"
            "    print('ẹ wá jẹun' if wav.getnframes() == 800 else '')\n",
            encoding="utf-8")
        self.assertEqual(cli("freeze", self.manifest), cli("verify", self.manifest))
        self.assertNotIn(self.ref["reference"], self.lock.read_text())
        info = json.loads(cli("run", self.manifest, self.output, "--timeout", "5",
                              "--exec", sys.executable, stub, "x && echo no"))
        self.assertEqual(info["failures"], 0)
        rows = list(benchmark.rows(self.output))
        self.assertEqual([r["hypothesis"] for r in rows], [self.ref["reference"], ""])
        self.assertTrue(all(row["latency_ms"] > 0 and row["run_id"] == info["run_id"] for row in rows))
        stub.unlink()
        score = json.loads(cli("score", self.manifest, self.output, "--country", "NG", "--json"))
        self.assertEqual(score["models"]["demo"]["overall"]["wer_pct"], 25.0)
        self.assertEqual(score["runs"]["demo"], info)
        balanced = json.loads(cli("score", self.manifest, self.output, "--average", "tests", "--json"))
        self.assertEqual(balanced["models"]["demo"]["overall"]["wer_pct"], 50.0)
        self.assertEqual(balanced["runs"]["demo"], info)
        self.output.write_bytes(self.output.read_bytes().replace(b"clip-1", b"clip-A"))
        self.assertIn("changed", cli("score", self.manifest, self.output, ok=False))

    def test_checksums_and_metadata(self):
        self.write_refs(dict(self.ref, audio_sha256=recordings.digest(self.audio.read_bytes()),
                             reference_sha256=recordings.digest(self.ref["reference"].encode())))
        self.freeze()
        recordings.dataset(self.manifest)
        self.write_refs(dict(self.ref, category="isolated"))
        with self.assertRaisesRegex(ValueError, "changed"):
            recordings.dataset(self.manifest)
        self.write_refs(dict(self.ref, reference="different"))
        with self.assertRaisesRegex(ValueError, "changed"):
            recordings.dataset(self.manifest)
        self.write_refs(self.ref)
        self.audio.write_bytes(wav_data(bytes(1602)))
        with self.assertRaisesRegex(ValueError, "changed"):
            recordings.dataset(self.manifest)

    def test_invalid_rows_cannot_be_frozen(self):
        for fields in ({"reference": " "}, {"reference_source": "illustrative"},
                       {"reference_source": "model"}, {"audio_sha256": "wrong"},
                       {"reference_sha256": "wrong"}, {"audio": "audio/../other.wav"},
                       {"audio": str(self.audio)}, {"audio": "audio/missing.wav"},
                       {"audio": "audio\\file.wav"}, {"hypothesis": "model"}):
            self.write_refs(dict(self.ref, **fields))
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.freeze()
            self.assertFalse(self.lock.exists())
        for rows in ([], [self.ref, self.ref], [self.ref, dict(self.ref, id="different")]):
            self.write_refs(*rows)
            with self.assertRaises(ValueError):
                self.freeze()

    def test_mixed_annotations(self):
        self.write_refs(dict(self.ref, language="en", category="code-switching", languages=["en", "yo"],
                             reference="Please ẹ wá jẹun", switches=["ẹ wá jẹun"]))
        self.freeze()
        recordings.dataset(self.manifest)

    def test_escaping_symlink(self):
        outside = self.folder / "outside.wav"
        self.audio.rename(outside)
        self.audio.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "audio/"):
            self.freeze()

    def test_no_overwrites_or_implicit_execution(self):
        self.freeze()
        with self.assertRaises(FileExistsError):
            self.freeze()
        cli("run", self.manifest, self.output, ok=False)
        cli("run", self.manifest, self.output, "--exec", ok=False)
        cli("run", self.manifest, self.output, "--ex", "invalid", ok=False)
        for timeout in ("0", "-2", "nan", "inf"):
            cli("run", self.manifest, self.output, "--timeout", timeout, "--exec", "invalid", ok=False)
        self.assertFalse(self.output.exists())
        self.output.parent.mkdir()
        self.output.write_bytes(b"existing results")
        with self.assertRaises(FileExistsError):
            recordings.run(self.manifest, self.output, ["invalid"], 5)
        self.assertEqual(self.output.read_bytes(), b"existing results")

    def test_run_identity_and_coverage(self):
        self.add_short_clip()
        fingerprint, clips, _ = self.freeze()
        receipt = recordings.run(self.manifest, self.output, [sys.executable, "-c", "print('test')"], 5)
        with self.assertRaisesRegex(ValueError, "different dataset"):
            recordings.verify_run(self.output, "other", clips)
        rows = list(benchmark.rows(self.output))
        for replacement in ([rows[0]], [rows[0], rows[0]],
                            [rows[0], dict(rows[1], run_id="other")]):
            self.output.write_bytes(b"".join(recordings.encoded(r) for r in replacement))
            receipt["predictions_sha256"] = recordings.digest(self.output.read_bytes())
            recordings.receipt_path(self.output).write_bytes(recordings.encoded(receipt))
            with self.assertRaises(ValueError):
                recordings.verify_run(self.output, fingerprint, clips)

    def test_timeout_is_audited_for_each_row(self):
        self.add_short_clip()
        self.freeze()
        with self.assertRaisesRegex(ValueError, "2 failed"):
            recordings.run(self.manifest, self.output, [sys.executable, "-c", "import time; time.sleep(2)"], .03)
        self.assertEqual([r["error"] for r in benchmark.rows(self.output)], ["timeout", "timeout"])
        self.assertIn("incomplete", cli("score", self.manifest, self.output, ok=False))
        with self.assertRaises(ValueError):
            recordings.run(self.manifest, self.output, ["invalid"], 1)

    def test_unavailable_adapter_and_invalid_responses(self):
        cases = [([str(self.folder / "missing-program")], "launch"),
                 ([sys.executable, "-c", "raise SystemExit(2)"], "exit"),
                 ([sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes([255]))"], "invalid_utf8")]
        for command, reason in cases:
            result = recordings.transcribe(command, self.audio, 5)
            self.assertEqual(result["error"], reason)
            self.assertNotIn("hypothesis", result)

    def test_invalid_audio(self):
        for check in recordings.CHECKS.values():
            for bad in (b"", b"broken", b"ID3", b"RIFF", b"fLaC"):
                with self.assertRaises(ValueError):
                    check(bad)
        for data in (wav_data(b""), wav_data(bytes(20))[:-4], wav_data(wav_data(bytes(20))),
                     wav_data(b"\0\0C2PA"), wav_data(b"jumb")):
            with self.assertRaises(ValueError):
                recordings.check_wav(data)

    def test_partial_pcm_frames(self):
        for channels, size in ((1, 3), (1, 99), (2, 6), (2, 7)):
            with self.subTest(channels=channels, size=size):
                self.audio.write_bytes(wav_data(bytes(size), channels))
                with self.assertRaisesRegex(ValueError, "partial WAV frames"):
                    self.freeze()
                self.assertFalse(self.lock.exists())
        with self.assertRaisesRegex(ValueError, "truncated WAV container"):
            recordings.check_wav(wav_data(bytes(3))[:-1])
        recordings.check_wav(wav_data(bytes(4), channels=2))

    def test_compressed_headers(self):
        # Synthetic container structures for frame and metadata checks only.
        stream = ((16000 << 44) | 1600).to_bytes(8, "big")
        flac = b"fLaC\x80\0\0\x22" + bytes(10) + stream + bytes(16) + b"\xff\xf8" + bytes(10)
        mp3 = b"ID3" + bytes(7) + 3 * (b"\xff\xfb\x90\0" + bytes(413))
        recordings.check_flac(flac)
        recordings.check_mp3(mp3)
        with self.assertRaises(ValueError):
            recordings.check_mp3(mp3[:-1])
        with self.assertRaises(ValueError):
            recordings.check_flac(flac[:-10])


if __name__ == "__main__":
    unittest.main()
