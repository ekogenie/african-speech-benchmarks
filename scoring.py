"""Deterministic corpus WER. Only language and the two transcript texts enter scoring."""

import re
import unicodedata
from decimal import Decimal, ROUND_HALF_UP

VERSION = "normalized-wer-v1.1"
_TONE_MARKS = str.maketrans("", "", "\u0300\u0301\u0302\u0304\u030c")
_PIDGIN = {
    "the": "di", "that": "dat", "that's": "dat's", "this": "dis",
    "them": "dem", "their": "dia", "deir": "dia", "people": "pipo", "pipu": "pipo",
    "person": "pesin", "persin": "pesin", "say": "sey", "when": "wen", "with": "wit",
    "other": "oda", "others": "odas", "another": "anoda", "together": "togeda",
    "after": "afta", "before": "bifor", "thing": "tin", "things": "tins",
    "money": "moni", "better": "beta", "there": "dere", "then": "den",
    "watin": "wetin", "commot": "comot",
}
_SMALL = {word: i for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {word: i * 10 for i, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000}
_ORDINALS = dict(zip(
    ("zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
     "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth").split(), _SMALL))
_ORDINALS.update({w[:-1] + "ieth": w for w in _TENS})
_ORDINALS.update({w + "th": w for w in ("hundred", *_SCALES)})
_METRIC = re.compile(r"(?<=\d)(?=(?:[μnumcdhk]?[glm]|mcg|mmhg|hz|khz|mhz|ghz|ms)\b)")
_CURRENCY = {"£": "pound", "$": "dollar", "€": "euro", "₦": "naira"}
_AMOUNT = re.compile(r"([£$€₦])\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*([£$€₦])")


def _amount(match):
    symbol, digits = match[1] or match[4], match[2] or match[3]
    plural = "" if symbol == "₦" or Decimal(digits) == 1 else "s"
    return f" {digits} {_CURRENCY[symbol]}{plural} "


def _ordinal(n):
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return str(n) + suffix


def _numbers(words):
    """Fold English number phrases while keeping digit sequences and ordinals distinct."""
    i = 0
    while i < len(words):
        total = current = 0
        previous = None
        last_scale = float("inf")
        ordinal = False
        start = i
        while i < len(words):
            word = _ORDINALS.get(words[i], words[i])
            if word in _TENS and previous in (None, "scale", "hundred"):
                current += _TENS[word]
                previous = "tens"
            elif word in _SMALL and (previous in (None, "scale", "hundred")
                                     or previous == "tens" and 0 < _SMALL[word] < 10):
                current += _SMALL[word]
                previous = "unit"
            elif word == "hundred" and previous in ("unit", "tens") and 1 <= current < 100:
                current *= 100
                previous = "hundred"
            elif word in _SCALES and current and _SCALES[word] < last_scale:
                last_scale = _SCALES[word]
                total += current * last_scale
                current = 0
                previous = "scale"
            elif (word == "and" and previous in ("hundred", "scale") and i + 1 < len(words)
                  and (_ORDINALS.get(words[i + 1], words[i + 1]) in _SMALL
                       or _ORDINALS.get(words[i + 1], words[i + 1]) in _TENS)):
                pass
            else:
                break
            i += 1
            if words[i - 1] in _ORDINALS:
                ordinal = True
                break
        if i > start:
            yield _ordinal(total + current) if ordinal else str(total + current)
        else:
            yield words[i]
            i += 1


def tokens(text, lang):
    """Apply the same fixed, language-scoped rules to reference and hypothesis."""
    if lang not in {"en", "en-NG", "pcm", "yo", "ig", "mixed"}:
        raise ValueError(f"Unknown scoring language {lang!r}")
    if not isinstance(text, str):
        raise TypeError("Expected transcript text. Missing predictions require explicit handling.")
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'").replace("‘", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    text = _METRIC.sub(" ", text)
    english_numbers = lang in ("en", "en-NG", "pcm")
    if english_numbers:
        text = _AMOUNT.sub(_amount, text)
        text = re.sub(r"(?<=\d)\s*%", " percent ", text)
        text = re.sub(r"(?<=\d)\s*/\s*(?=\d)", " over ", text)
    # Preserve decimal points inside numbers and apostrophes inside words.
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    text = re.sub(r"([£$€₦%/])", r" \1 ", text)
    text = "".join(c if c.isalnum() or c in "'.£$€₦%/" or unicodedata.category(c).startswith("M")
                   else " " for c in text)
    words = [word.strip("'") for word in text.split()]
    words = [word for word in words if word]
    if lang in ("ig", "yo"):
        words = [unicodedata.normalize("NFC", unicodedata.normalize("NFD", word).translate(_TONE_MARKS))
                 for word in words]
    if english_numbers:
        words = list(_numbers(words))
    if lang == "pcm":
        words = [_PIDGIN.get(word, word) for word in words]
    return words


def _edits(reference, hypothesis):
    """Levenshtein counts with ties resolved diagonal, deletion, then insertion."""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, left in enumerate(reference, 1):
        row = [(i, 0, i, 0)]
        for j, right in enumerate(hypothesis, 1):
            e, s, d, a = previous[j - 1]
            different = int(left != right)
            best = (e + different, s + different, d, a)
            if previous[j][0] + 1 < best[0]:
                e, s, d, a = previous[j]
                best = (e + 1, s, d + 1, a)
            if row[-1][0] + 1 < best[0]:
                e, s, d, a = row[-1]
                best = (e + 1, s, d, a + 1)
            row.append(best)
        previous = row
    return previous[-1]


def percent(part, total):
    """Return a percentage rounded half up to two places."""
    return float((Decimal(part * 100) / total).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def accuracy(errors, words):
    """Decide the display bracket before rounding."""
    if not words:
        return None
    return "<50%" if 2 * errors > words else f"{percent(words - errors, words):.2f}%"


def counts(reference, hypothesis):
    """Return edit counts for two token sequences."""
    errors, substitutions, deletions, insertions = _edits(reference, hypothesis)
    return dict(words=len(reference), errors=errors, substitutions=substitutions,
                deletions=deletions, insertions=insertions)


def score(rows, lang):
    """Pool edit counts across clips. A zero-word group has no rate."""
    totals = dict(clips=0, words=0, errors=0, substitutions=0, deletions=0, insertions=0)
    for row in rows:
        tally = counts(tokens(row["reference"], lang), tokens(row["hypothesis"], lang))
        totals["clips"] += 1
        for key, value in tally.items():
            totals[key] += value
    totals["wer"] = percent(totals["errors"], totals["words"]) if totals["words"] else None
    return totals


def wer(rows, lang):
    return score(rows, lang)["wer"]
