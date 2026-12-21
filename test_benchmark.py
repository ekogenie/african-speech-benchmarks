"""Regression checks using invented transcripts, identifiers and timestamps."""

import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import benchmark
import scoring


ROOT = Path(__file__).resolve().parent
REFERENCE = dict(id="item-01", country="NG", language="en-NG", category="scripted",
                 reference_source="human", reference="gate three")
PREDICTION = dict(id="item-01", hypothesis="gate 3")
CALL = dict(id="call-a", system="Cascade", speech_end_ms=100, reply_start_ms=600)


class Normalization(unittest.TestCase):
    def test_cardinals_ordinals_currency_and_units(self):
        for left, right in [
            ("thirty three", "33"), ("thirty-third", "33rd"),
            ("one hundred and two", "102"), ("seven percent", "7%"),
            ("₦1,250", "one thousand two hundred and fifty naira"),
            ("13€", "thirteen euros"), ("3.5mL", "3.5 mL"),
            ("2/7", "two over seven"), ("nine mm", "9mm"),
        ]:
            with self.subTest(left=left):
                self.assertEqual(scoring.tokens(left, "en-NG"), scoring.tokens(right, "en-NG"))

    def test_content_changes_stay_visible(self):
        for left, right in [
            ("two one", "21"), ("one", "first"), ("₦12", "£12"), ("2.5", "25"),
            ("seven mm", "seven"), ("I", "1"), ("to to", "to"), ("Dutse", "Dutseh"),
        ]:
            with self.subTest(left=left):
                self.assertNotEqual(scoring.tokens(left, "en-NG"), scoring.tokens(right, "en-NG"))

    def test_language_boundaries_and_text_composition(self):
        self.assertEqual(scoring.tokens("the people", "pcm"), ["di", "pipo"])
        for tag in ("ig", "yo", "mixed", "en-NG"):
            self.assertEqual(scoring.tokens("the people", tag), ["the", "people"])
        self.assertNotEqual(scoring.tokens("dem", "pcm"), scoring.tokens("they", "pcm"))
        self.assertEqual(scoring.tokens("Ọmọ́", "yo"), ["ọmọ"])
        self.assertNotEqual(scoring.tokens("Ọmọ́", "yo"), ["omo"])
        self.assertEqual(scoring.tokens("Ọ\u0301", "mixed"), scoring.tokens("Ọ́", "mixed"))
        self.assertNotEqual(scoring.tokens("Ọmọ́", "mixed"), ["ọmọ"])
        self.assertEqual(scoring.tokens("n'ụlọ", "ig"), scoring.tokens("n’ụlọ", "ig"))
        self.assertNotEqual(scoring.tokens("ụlọ", "ig"), ["ulo"])
        with self.assertRaises(ValueError):
            scoring.tokens("hello", "unknown")

    def test_bracket_uses_edit_counts_before_rounding(self):
        self.assertEqual(scoring.accuracy(1, 2), "50.00%")
        self.assertEqual(scoring.percent(10001, 20001), 50.0)
        self.assertEqual(scoring.accuracy(10001, 20001), "<50%")
        self.assertEqual(scoring.accuracy(3, 1), "<50%")
        self.assertIsNone(scoring.accuracy(0, 0))
        self.assertEqual(scoring.percent(1, 32), 3.13)

    def test_pooling_and_insertions(self):
        rows = [dict(reference="go", hypothesis="go go go go"),
                dict(reference="go home", hypothesis="go")]
        result = scoring.score(rows, "en")
        self.assertEqual(result, dict(clips=2, words=3, errors=4, substitutions=0,
                                      insertions=3, deletions=1, wer=133.33))
        self.assertIsNone(scoring.wer([], "en"))

    def test_edit_counts_against_full_matrix(self):
        sequences = [w for n in range(5) for w in itertools.product("ab", repeat=n)]
        for ref, hyp in itertools.product(sequences, repeat=2):
            grid = [[i + j for j in range(len(hyp) + 1)] for i in range(len(ref) + 1)]
            for i, a in enumerate(ref, 1):
                for j, b in enumerate(hyp, 1):
                    grid[i][j] = min(grid[i - 1][j] + 1, grid[i][j - 1] + 1,
                                     grid[i - 1][j - 1] + (a != b))
            counts = scoring.counts(ref, hyp)
            edits = counts["substitutions"] + counts["deletions"] + counts["insertions"]
            self.assertEqual(counts["errors"], edits)
            self.assertEqual(edits, grid[-1][-1])


class Kit(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(dir=ROOT)
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)

    def write(self, name, *rows):
        path = self.directory / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(ROOT / "benchmark.py"), *args],
                              cwd=self.directory, text=True, capture_output=True)

    def test_example_from_another_directory(self):
        run = self.cli("--json")
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertTrue(result["example"])
        self.assertEqual(result["reference_source"], "illustrative")
        a, b = result["models"]["model-a"], result["models"]["model-b"]
        self.assertEqual(len(a["groups"]), 16)
        self.assertEqual(a["overall"]["words"], 109)
        self.assertEqual(a["overall"]["errors"], 9)
        self.assertEqual(a["overall"]["retention_pct"], 75.0)
        self.assertEqual(b["overall"]["retention_pct"], 25.0)
        self.assertEqual(result["calls"]["Cascade"]["missing"], 1)
        isolated = next(r for r in b["by_category"] if r["category"] == "isolated")
        self.assertEqual(isolated["accuracy"], "<50%")
        text = self.cli()
        self.assertIn("Illustrative", text.stdout)
        self.assertIn("3/4 replies", text.stdout)
        self.assertIn("<50%", text.stdout)

    def test_country_and_language_filters(self):
        data = benchmark.report(None, None, None, language="en", country="NG")
        self.assertNotIn("calls", data)
        self.assertEqual(data["models"]["model-a"]["overall"]["clips"], 3)
        mixed = benchmark.report(None, None, None, language="yo", category="code-switching")
        self.assertEqual(mixed["models"]["model-a"]["overall"]["clips"], 2)
        self.assertEqual(mixed["models"]["model-a"]["by_country_language"], [])
        with self.assertRaisesRegex(ValueError, "no transcripts"):
            benchmark.report(None, None, None, country="KE")
        with self.assertRaisesRegex(ValueError, "separately"):
            benchmark.report(None, None, self.write("calls", CALL), language="en")

    def test_switch_directions(self):
        run = self.cli("--category", "code-switching", "--language", "yo")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("en-NG → yo", run.stdout)
        self.assertIn("yo → en-NG", run.stdout)
        self.assertNotIn("pcm → ig", run.stdout)
        run = self.cli("--calls", ROOT / "examples" / "calls.jsonl")
        self.assertIn("Illustrative voice replies", run.stdout)

    def test_country_totals_and_clip_alignment(self):
        refs = self.write("refs", REFERENCE,
                          dict(REFERENCE, id="item-02", country="KE", language="en-KE"))
        model = self.write("model", dict(PREDICTION, id="item-02", hypothesis="", latency_ms=0),
                           PREDICTION)
        run = self.cli("--refs", refs, "--predictions", model, "--language", "en", "--json")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)["models"]["model"]
        self.assertEqual(report["overall"]["accuracy"], "50.00%")
        self.assertEqual(report["overall"]["latency_ms"], dict(observed=1, p50=0, p95=0))
        by_country = {row["country"]: row for row in report["by_country_language"]}
        self.assertEqual(by_country["NG"]["wer_pct"], 0)
        self.assertEqual(by_country["KE"]["deletions"], 2)
        self.assertIsNone(by_country["NG"]["latency_ms"]["p50"])

    def test_equal_weight_for_unequal_tests(self):
        refs = self.write("refs",
                          dict(REFERENCE, test="short", reference="go"),
                          dict(REFERENCE, id="item-02", test="long"),
                          dict(REFERENCE, id="item-03", test="long",
                               reference="I need to leave before five now"))
        model = self.write("demo",
                           dict(PREDICTION, hypothesis=""),
                           dict(PREDICTION, id="item-02"),
                           dict(PREDICTION, id="item-03", hypothesis="I need to leave before 5 now"))
        flags = ("--refs", refs, "--predictions", model)
        pooled = json.loads(self.cli(*flags, "--json").stdout)
        self.assertEqual(pooled["average"], "pooled")
        self.assertEqual(pooled["models"]["demo"]["overall"]["wer_pct"], 10.0)
        result = json.loads(self.cli(*flags, "--average", "tests", "--json").stdout)
        self.assertEqual(result["average"], "tests")
        info = result["models"]["demo"]
        for summary in [info["overall"], *info["by_category"], *info["by_country_language"], *info["groups"]]:
            self.assertEqual(summary["tests"], 2)
            self.assertEqual(summary["words"], 10)
            self.assertEqual(summary["errors"], 1)
            self.assertEqual(summary["wer_pct"], 50.0)
            self.assertEqual(summary["accuracy"], "50.00%")
        self.assertIn("Equal weight per test", self.cli(*flags, "--average", "tests").stdout)

    def test_average_uses_unrounded_weights_and_brackets(self):
        def clip(test, errors, words):
            return dict(test=test, words=words, errors=errors, substitutions=errors,
                        insertions=0, deletions=0, kept=0, marked=0, latency=None)

        result = benchmark.summarize([clip("a", 1, 6), clip("b", 0, 7)], "tests")
        self.assertEqual(result["wer_pct"], 8.33)
        self.assertEqual(result["accuracy"], "91.67%")
        below = benchmark.summarize([clip("a", 1, 1), clip("b", 1, 20001)], "tests")
        self.assertEqual(below["wer_pct"], 50.0)
        self.assertEqual(below["accuracy"], "<50%")

    def test_test_labels_required_only_inside_selected_slice(self):
        model = self.write("model", PREDICTION, dict(PREDICTION, id="item-02"))
        for label in [None, "", 1, "  ", " test"]:
            refs = self.write("refs", dict(REFERENCE, test="one"),
                              dict(REFERENCE, id="item-02", category="isolated", test=label))
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "item-02 needs a nonempty test"):
                benchmark.report(refs, [model], None, average="tests")
        report = benchmark.report(refs, [model], None, category="scripted", average="tests")
        self.assertEqual(report["models"]["model"]["overall"]["tests"], 1)
        with self.assertRaisesRegex(ValueError, "needs a nonempty test"):
            benchmark.report(None, None, None, average="tests")
        with self.assertRaisesRegex(ValueError, "needs reference"):
            benchmark.report(None, None, self.write("calls", CALL), average="tests")

    def test_country_matches_associated_variety(self):
        with self.assertRaisesRegex(ValueError, "conflicts with country"):
            benchmark.reference(dict(REFERENCE, country="GH"))
        mixed = dict(REFERENCE, language="yo", category="code-switching",
                     languages=["yo", "en-GH"], reference="Ẹ wá, gate three", switches=["gate three"])
        with self.assertRaisesRegex(ValueError, "conflicts with country"):
            benchmark.reference(mixed)
        self.assertEqual(benchmark.reference(dict(mixed, languages=["yo", "en-NG"]))["country"], "NG")
        self.assertEqual(benchmark.reference(dict(REFERENCE, country="GH", language="en"))["country"], "GH")

    def test_model_failure_is_not_a_blank_transcript(self):
        for error in ("timeout", False, "", 0, []):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, "prediction error"):
                benchmark.prediction(dict(PREDICTION, hypothesis="", error=error))
        self.assertEqual(benchmark.prediction(dict(PREDICTION, hypothesis="", error=None)), ("", None))

    def test_reference_guard(self):
        for changes in [dict(reference_source=None), dict(reference_source="prediction"),
                        dict(hypothesis="untrusted"), dict(reference="..."),
                        dict(reference=None), dict(country="nigeria"), dict(category="other"),
                        dict(language=""), dict(switches=["switch"])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                benchmark.reference(dict(REFERENCE, **changes))
        refs = self.write("refs", REFERENCE,
                          dict(REFERENCE, id="item-02", reference_source="illustrative"))
        with self.assertRaisesRegex(ValueError, "separate runs"):
            benchmark.report(refs, [self.write("model", PREDICTION)], None)
        for bad in (dict(PREDICTION, reference="gate"), dict(PREDICTION, hypothesis=None)):
            with self.assertRaises(ValueError):
                benchmark.prediction(bad)

    def test_valid_switches_must_be_present_in_the_reference(self):
        mixed = dict(REFERENCE, category="code-switching", reference="I said ẹ wá",
                     languages=["en-NG", "yo"], switches=["ẹ wá"])
        self.assertEqual(benchmark.reference(mixed)["phrases"], [["ẹ", "wá"]])
        for changes in [dict(languages=["yo", "en-NG"]), dict(languages=["en-NG", "en"]),
                        dict(switches=[]), dict(switches=["ẹ wá", "ẹ wá"]),
                        dict(switches=["..."]), dict(switches=["wá ẹ"])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                benchmark.reference(dict(mixed, **changes))

    def test_retention_requires_contiguous_words_without_reuse(self):
        phrases = [["call", "me"], ["call", "me"]]
        self.assertEqual(benchmark.matched(["call", "me"], phrases), 1)
        self.assertEqual(benchmark.matched(["call", "for", "me"], phrases), 0)
        self.assertEqual(benchmark.matched(["call", "me", "and", "call", "me"], phrases), 2)

    def test_missing_duplicate_extra_ids_even_outside_filters(self):
        refs = self.write("refs", REFERENCE, dict(REFERENCE, id="item-02", category="isolated"))
        for cases in [[PREDICTION], [PREDICTION, PREDICTION],
                      [PREDICTION, dict(PREDICTION, id="unknown")]]:
            model = self.write("model", *cases)
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                benchmark.report(refs, [model], None, category="scripted")
        refs = self.write("refs", REFERENCE)
        model = self.write("model", PREDICTION)
        with self.assertRaisesRegex(ValueError, "duplicate model"):
            benchmark.report(refs, [model, model], None)
        with self.assertRaisesRegex(ValueError, "repeats"):
            benchmark.report(self.write("dupes", REFERENCE, REFERENCE), [model], None)

    def test_cli_errors(self):
        for invalid in ["", "{}", "[1,2]", "{", '{"id":"1","id":"2"}', '{"id":"  "}', '{"id":1}']:
            path = self.directory / "bad.jsonl"
            path.write_text(invalid, encoding="utf-8")
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list(benchmark.rows(path))
        result = self.cli("--refs", "refs.jsonl")
        self.assertEqual(result.returncode, 2)
        self.assertIn("together", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)

    def test_invalid_timestamps(self):
        for latency in (-1, False, float("nan"), float("-inf"), float("inf"), "20"):
            with self.subTest(latency=latency), self.assertRaises(ValueError):
                benchmark.prediction(dict(PREDICTION, latency_ms=latency))
            for key in ("speech_end_ms", "reply_start_ms"):
                row = dict(CALL, **{key: latency})
                with self.subTest(key=key, latency=latency), self.assertRaises(ValueError):
                    benchmark.calls(self.write("bad", row))

    def test_overlaps_missing_and_zero_gaps(self):
        turns = self.write("calls", CALL, dict(CALL, id="call-b", reply_start_ms=20),
                           dict(CALL, id="call-c", reply_start_ms=None),
                           dict(CALL, id="call-d", reply_start_ms=100))
        summary = benchmark.calls(turns)["Cascade"]
        self.assertEqual(summary, dict(turns=4, replies=3, missing=1, overlaps=1,
                                       gap_ms=dict(observed=2, p50=0, p95=500)))
        missed = benchmark.calls(self.write("missed", dict(CALL, reply_start_ms=None)))
        self.assertEqual(missed["Cascade"]["gap_ms"], dict(observed=0, p50=None, p95=None))
        self.assertEqual(benchmark.timing(range(1, 21)), dict(observed=20, p50=10, p95=19))

    def test_call_alignment(self):
        for rows in [[CALL, CALL], [CALL, dict(CALL, system="Native", id="call-b")],
                     [CALL, dict(CALL, system="Native", speech_end_ms=150)],
                     [{k: v for k, v in CALL.items() if k != "reply_start_ms"}]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                benchmark.calls(self.write("calls", *rows))


if __name__ == "__main__":
    unittest.main()
