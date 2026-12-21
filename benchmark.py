"""Compare speech transcripts and voice reply times from local JSON Lines files."""

import argparse
import json
import math
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import scoring

EXAMPLES = Path(__file__).resolve().parent / "examples"
CATEGORIES = ("scripted", "spontaneous", "isolated", "code-switching")
AVERAGES = ("pooled", "tests")


def unique_object(pairs):
    """Prevent an accidental second copy of a JSON field from changing a score."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate field {key!r}")
        obj[key] = value
    return obj


def rows(path):
    seen = False
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_object)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                identifier(row, "id")
            except ValueError as exc:
                raise ValueError(f"{path.name} line {number} — {exc}") from exc
            seen = True
            yield row
    if not seen:
        raise ValueError(f"{path.name} is empty")


def identifier(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip() or not value.isprintable():
        raise ValueError(f"expected a nonempty {key} without outer whitespace")
    return value


def milliseconds(row, key):
    value = row.get(key)
    if type(value) not in (float, int) or value < 0 or not math.isfinite(value):
        raise ValueError(f"{row['id']} needs a finite, nonnegative {key}")
    return value


def language_rule(tag):
    if isinstance(tag, str):
        if re.fullmatch("en(-[A-Z]{2})?", tag):
            return "en"
        if tag in ("ig", "yo", "pcm"):
            return tag
    raise ValueError(f"unsupported language {tag!r}")


def in_scope(ref, country, language, category):
    if (country and ref["country"] != country) or (category and ref["category"] != category):
        return False
    if not language:
        return True
    if ref["category"] == "code-switching" and category != "code-switching":
        return False
    if language == "en":
        return any(language_rule(tag) == "en" for tag in ref["languages"])
    return language in ref["languages"]


def matched(words, phrases):
    """Match each marked phrase left to right, without reusing words."""
    start = kept = 0
    for phrase in phrases:
        for i in range(start, len(words) - len(phrase) + 1):
            if words[i:i + len(phrase)] == phrase:
                kept += 1
                start = i + len(phrase)
                break
    return kept


def reference(row):
    key = row["id"]
    source = row.get("reference_source")
    if source not in ("human", "illustrative") or "hypothesis" in row:
        raise ValueError(f"{key} requires a separate human or illustrative reference")
    country = identifier(row, "country")
    if not re.fullmatch("[A-Z]{2}", country):
        raise ValueError(f"{key} needs a two-letter country code")
    language = row.get("language")
    rule = language_rule(language)
    languages = [language]
    category = row.get("category")
    if category not in CATEGORIES:
        raise ValueError(f"{key} needs one of {', '.join(CATEGORIES)}")
    text = row.get("reference")
    if not isinstance(text, str):
        raise ValueError(f"{key} needs a reference transcript")

    phrases = []
    if category == "code-switching":
        languages = row.get("languages")
        if not isinstance(languages, list) or len(languages) < 2 or languages[0] != language:
            raise ValueError(f"{key} must list its languages, starting with {language}")
        if len({language_rule(tag) for tag in languages}) != len(languages):
            raise ValueError(f"{key} needs distinct languages")
        rule = "mixed"
        switches = row.get("switches")
        if not isinstance(switches, list) or not switches or not all(isinstance(s, str) for s in switches):
            raise ValueError(f"{key} needs a list of switched phrases")
        phrases = [scoring.tokens(s, rule) for s in switches]
    elif row.get("switches") is not None or row.get("languages") is not None:
        raise ValueError(f"{key} has switch annotations outside code-switching")

    for tag in languages:
        if tag.startswith("en-") and tag[3:] != country:
            raise ValueError(f"{key} language {tag} conflicts with country {country}")
    words = scoring.tokens(text, rule)
    if not words or not all(phrases) or matched(words, phrases) != len(phrases):
        raise ValueError(f"{key} needs reference words containing every marked phrase in order")
    return dict(country=country, language=language, languages=languages, category=category,
                rule=rule, words=words, phrases=phrases, source=source, test=row.get("test"))


def indexed(path, convert):
    result = {}
    for row in rows(path):
        key = row["id"]
        if key in result:
            raise ValueError(f"{path.name} repeats ID {key!r}")
        result[key] = convert(row)
    return result


def prediction(row):
    if row.get("error") is not None:
        raise ValueError(f"{row['id']} has a prediction error. Resolve failures before scoring.")
    if not isinstance(row.get("hypothesis"), str) or "reference" in row:
        raise ValueError(f"{row['id']} requires a separate text hypothesis")
    latency = milliseconds(row, "latency_ms") if "latency_ms" in row else None
    return row["hypothesis"], latency


def timing(values):
    values = sorted(v for v in values if v is not None)
    n = len(values)
    # Nearest rank, using zero-based indices.
    return dict(observed=n, p50=values[(n - 1) // 2] if n else None,
                p95=values[(95 * n - 1) // 100] if n else None)


def summarize(clips, average="pooled"):
    totals = {field: sum(c[field] for c in clips)
              for field in ("words", "errors", "substitutions", "insertions", "deletions")}
    rate = Fraction(totals["errors"], totals["words"])
    if average == "tests":
        # Keep one rational ratio per test until the final display step.
        tests = defaultdict(lambda: [0, 0])
        for clip in clips:
            counts = tests[clip["test"]]
            counts[0] += clip["errors"]
            counts[1] += clip["words"]
        totals["tests"] = len(tests)
        rate = sum(Fraction(e, w) for e, w in tests.values()) / len(tests)
    kept, marked = sum(c["kept"] for c in clips), sum(c["marked"] for c in clips)
    return dict(clips=len(clips), **totals, wer_pct=scoring.percent(rate.numerator, rate.denominator),
                accuracy=scoring.accuracy(rate.numerator, rate.denominator),
                phrases_kept=kept, phrases_marked=marked,
                retention_pct=scoring.percent(kept, marked) if marked else None,
                latency_ms=timing(c["latency"] for c in clips))


def breakdown(clips, *fields, average="pooled"):
    groups = defaultdict(list)
    for clip in clips:
        groups[tuple(clip[f] for f in fields)].append(clip)
    return [{**dict(zip(fields, key)), **summarize(group, average)} for key, group in sorted(groups.items())]


def compare(refs, drafts, name, selected, average="pooled"):
    missing = refs.keys() - drafts.keys()
    extra = drafts.keys() - refs.keys()
    if missing or extra:
        raise ValueError(f"{name} has {len(missing)} missing and {len(extra)} unexpected IDs. "
                         f"Check {min(missing or extra)!r}.")
    clips = []
    for key in selected:
        ref = refs[key]
        text, latency = drafts[key]
        words = scoring.tokens(text, ref["rule"])
        clips.append(dict(country=ref["country"], language=ref["language"], languages=tuple(ref["languages"]),
                          category=ref["category"], test=ref["test"], latency=latency,
                          marked=len(ref["phrases"]), kept=matched(words, ref["phrases"]),
                          **scoring.counts(ref["words"], words)))
    single = [row for row in clips if row["category"] != "code-switching"]
    return dict(overall=summarize(clips, average),
                by_category=breakdown(clips, "category", average=average),
                by_country_language=breakdown(single, "country", "language", average=average),
                groups=breakdown(clips, "country", "language", "languages", "category", average=average))


def calls(path):
    systems = defaultdict(dict)
    ends = {}
    for row in rows(path):
        key = row["id"]
        system = identifier(row, "system")
        end = milliseconds(row, "speech_end_ms")
        if key in systems[system]:
            raise ValueError(f"{system} repeats call ID {key!r}")
        if ends.setdefault(key, end) != end:
            raise ValueError(f"{key} has different speech end times across systems")
        if "reply_start_ms" not in row:
            raise ValueError(f"{key} needs reply_start_ms or null for a missing reply")
        gap = None if row["reply_start_ms"] is None else milliseconds(row, "reply_start_ms") - end
        systems[system][key] = gap

    reports = {}
    for system, turns in systems.items():
        if ends.keys() != turns.keys():
            raise ValueError(f"{system} is missing calls. Keep missing replies as null.")
        gaps = [gap for gap in turns.values() if gap is not None]
        reports[system] = dict(turns=len(turns), replies=len(gaps), missing=len(turns) - len(gaps),
                               overlaps=sum(g < 0 for g in gaps),
                               gap_ms=timing(g for g in gaps if g >= 0))
    return reports


def report(ref_path, model_paths, call_path, *, country=None, language=None, category=None, average="pooled"):
    if average not in AVERAGES:
        raise ValueError(f"unknown averaging rule {average!r}")
    if country is not None and not re.fullmatch("[A-Z]{2}", country):
        raise ValueError("use a two-letter country code such as NG")
    example = not any((ref_path, model_paths, call_path))
    filtered = bool(country or language or category)
    if filtered and call_path:
        raise ValueError("run --calls separately from transcript filters")
    if language is not None:
        language_rule(language)
    if example:
        ref_path = EXAMPLES / "refs.jsonl"
        model_paths = [EXAMPLES / f"model-{name}.jsonl" for name in ("a", "b")]
        if not filtered:
            call_path = EXAMPLES / "calls.jsonl"
    if bool(ref_path) != bool(model_paths):
        raise ValueError("supply --refs and --predictions together")
    if average == "tests" and not ref_path:
        raise ValueError("--average tests needs reference transcripts")
    result = dict(scorer=scoring.VERSION, example=example)
    if ref_path:
        refs = indexed(ref_path, reference)
        sources = {ref["source"] for ref in refs.values()}
        if len(sources) != 1:
            raise ValueError("keep human and illustrative references in separate runs")
        result["reference_source"] = sources.pop()
        selected = [key for key, ref in refs.items() if in_scope(ref, country, language, category)]
        if not selected:
            raise ValueError("no transcripts match those filters")
        if average == "tests":
            for key in selected:
                try:
                    identifier(refs[key], "test")
                except ValueError as exc:
                    raise ValueError(f"{key} needs a nonempty test label for --average tests") from exc
        result["average"] = average
        if filtered:
            result["filters"] = dict(country=country, language=language, category=category)
        models = result["models"] = {}
        for path in model_paths:
            if path.stem in models:
                raise ValueError(f"duplicate model name {path.stem!r}. Use distinct file names.")
            models[path.stem] = compare(refs, indexed(path, prediction), path.stem, selected, average)
    if call_path:
        if call_path.resolve() == (EXAMPLES / "calls.jsonl").resolve():
            result["illustrative_calls"] = True
        result["calls"] = calls(call_path)
    return result


def format_timing(times):
    if times["observed"]:
        return f"{times['p50']:g} / {times['p95']:g} ms (n={times['observed']})"
    return "—"


def group_label(group):
    if "languages" in group:
        return f"{group['country']} · {' → '.join(group['languages'])}"
    if "country" in group:
        return f"{group['country']} · {group['language']}"
    return group.get("category", "All")


def display(result):
    if result["example"]:
        print("Illustrative transcripts and timings")
    elif "reference_source" in result:
        print(f"Reference source — {result['reference_source']}")
    if "models" in result:
        rule = "Equal weight per test" if result["average"] == "tests" else "Pooled word counts"
        print(f"{result['scorer']} · {rule} · Transcript p50 / p95")
        filters = result.get("filters", {})
        if filters:
            print(" · ".join(label for label in filters.values() if label))
        for name, model in result["models"].items():
            slices = (model["groups"] if filters.get("category") == "code-switching"
                      else model["by_country_language"] + model["by_category"])
            total = model["overall"]
            groups = [total] + [row for row in slices if row["clips"] < total["clips"]]
            width = max(20, max(len(group_label(g)) for g in groups) + 1)
            print(f"\n{name}\n{'Group':<{width}}{'Clips':>6}{'WER':>11}{'Accuracy':>11}  Transcript time")
            for group in groups:
                print(f"{group_label(group):<{width}}{group['clips']:>6}{group['wer_pct']:>10.2f}%"
                      f"{group['accuracy']:>11}  {format_timing(group['latency_ms'])}")
            if total["phrases_marked"]:
                print(f"Switched phrases kept · {total['phrases_kept']}/{total['phrases_marked']}"
                      f" ({total['retention_pct']:.2f}%)")
    if "calls" in result:
        label = "Illustrative voice replies" if result.get("illustrative_calls") and not result["example"] else "Voice replies"
        print(f"\n{label} · Time from end of speech to reply, p50 / p95")
        for name, row in result["calls"].items():
            print(f"{name} · {row['replies']}/{row['turns']} replies · {row['overlaps']} overlaps"
                  f" · {format_timing(row['gap_ms'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__ + " Run without files for an example.")
    parser.add_argument("--refs", type=Path, help="independent reference transcripts")
    parser.add_argument("--predictions", type=Path, nargs="+", help="one file per model")
    parser.add_argument("--calls", type=Path, help="paired speech and reply timestamps")
    parser.add_argument("--country", help="two-letter country code, e.g. NG")
    parser.add_argument("--language", help="single language (en includes all English regions) or a language in a selected switch")
    parser.add_argument("--category", choices=CATEGORIES, help="type of speech")
    parser.add_argument("--average", choices=AVERAGES, default="pooled",
                        help="weight by reference words (default) or give each named test equal weight")
    parser.add_argument("--json", action="store_true", help="include all group counts as JSON")
    args = parser.parse_args()
    try:
        result = report(args.refs, args.predictions, args.calls, country=args.country,
                        language=args.language, category=args.category, average=args.average)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)


if __name__ == "__main__":
    main()
