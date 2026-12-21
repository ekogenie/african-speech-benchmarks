# Score transcripts and voice replies

Run the invented examples from this folder with Python 3.9 or newer. Everything runs offline with the standard library.

```sh
python3 benchmark.py
python3 benchmark.py --country NG --language en
python3 benchmark.py --category code-switching
python3 benchmark.py --calls examples/calls.jsonl
python3 benchmark.py --json
python3 -m unittest
```

The English filter includes regional English tags. It leaves Pidgin and mixed speech out of the comparison. Use `--language pcm` for Nigerian Pidgin. Combine `--category code-switching` with `--language yo` to select switches involving Yorùbá in either direction.

## Bring your own transcripts

Start with [the example files](examples/README.md). Each line in a UTF-8 JSONL file holds one object. Match clips by `id`, in any order. Use a distinct file name for each model.

```sh
python3 benchmark.py --refs examples/refs.jsonl \
  --predictions examples/model-a.jsonl examples/model-b.jsonl \
  --category spontaneous --json
```

| Reference field | What to supply |
| --- | --- |
| `id` | A unique string shared with each prediction file |
| `reference_source` | `human` for independently transcribed speech or `illustrative` for invented examples. Keep them in separate runs. |
| `country` | Two-letter code for the associated speech variety. Use `NG` for Nigerian English even if the recording was made abroad. Regional tags, including those in mixed speech, must agree with the country. |
| `language` | `en`, regional English such as `en-NG`, `pcm`, `ig` or `yo`. Use the starting language for mixed speech. |
| `category` | `scripted` for reading, `spontaneous` for unscripted speech, `isolated` for a speaker’s turn heard alone or `code-switching` for mixed speech |
| `reference` | The words spoken |
| `languages`, `switches` | For mixed speech only, list distinct languages in order of first use and the phrases to preserve in spoken order. |
| `test` | A stable, nonempty group name for `--average tests`. Optional for pooled scoring. |

A prediction needs `id` and a text `hypothesis`. Use an empty string when a successful call returned no words. A non-null `error` field stops scoring. Optionally include `latency_ms` for the time to final transcript, measured from the same starting point across systems. Missing or repeated IDs stop the comparison, including outside the selected filters.

The source label is a declaration. Verify who wrote the transcripts, keep evaluation recordings out of training, and document how speakers and countries were selected. Keep language hints and recording conditions consistent between systems.

## Interpret the scores

- **Word error rate** pools substitutions, insertions and deletions across the selected clips and divides their sum by the normalized reference word count. Insertions can push WER above 100%.
- **Word accuracy** is 100% minus WER. Values below 50% display as `<50%` before rounding.
- **Switched phrases kept** counts contiguous word sequences in the transcript. The scorer looks for each marked phrase from left to right and never reuses a matched word. A translation can convey the meaning and still lose the phrase.
- **Timing** reports the nearest-rank p50 and p95 in milliseconds, with the number of available timings. With few samples, p95 often equals the slowest observation.

The [normalizer](scoring.py) applies the same rules to both texts. English and Nigerian Pidgin match “thirty three” with “33” and retain the difference between “one” and “first”. Pidgin alone accepts selected spelling variants. Igbo and Yorùbá ignore selected tone marks and keep letters such as “ọ” distinct from “o”. Mixed speech keeps tone marks and skips language-specific word substitutions and number conversion.

The normalizer is designed for speech, so check quantities separately. It strips minus signs from signed numerals and can treat trailing decimal zeros as a difference.

The JSON report includes edit counts, timings, speech categories and country breakdowns. Single-language country scores exclude mixed speech. The `groups` field keeps each ordered language combination separate.

## Give each test equal weight

The default `--average pooled` weights each reference word equally. With `--average tests`, every selected reference must have a `test` label. Each reported group pools words within each test, averages the resulting error rates equally, then rounds for display. The same average determines word accuracy. Timing and phrase counts stay unchanged.

Try this with the 16 invented clips. For this example only, each of the four categories is a separate test. Model A scores 8.26% WER pooled and 8.39% with equal weights.

```sh
python3 - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from benchmark import report

examples = Path("examples")
lines = (examples / "refs.jsonl").read_text(encoding="utf-8").splitlines()
refs = [json.loads(line) for line in lines]
with TemporaryDirectory(dir=".") as folder:
    tagged = Path(folder) / "refs.jsonl"
    rows = [json.dumps(dict(r, test=r["category"])) for r in refs]
    tagged.write_text("\n".join(rows), encoding="utf-8")
    for rule in ("pooled", "tests"):
        result = report(tagged, [examples / "model-a.jsonl"], None, average=rule)
        print(rule, result["models"]["model-a"]["overall"]["wer_pct"])
PY
```

## Measure spoken replies

Use [calls.jsonl](examples/calls.jsonl) as a template. Give each system the same call IDs and `speech_end_ms` timestamps. Measure `reply_start_ms` at the first audible reply on the same clock. Use `null` for no reply.

Reply delay is the gap after the caller finishes. Early replies count as overlaps. Only replies that start at or after the end of speech contribute to the delay percentiles. Run call timing separately when using transcript filters.
