"""Freeze speech recordings, run a local transcriber, or rescore a saved run."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid
import wave

import benchmark


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_flac(data):
    # Inspect STREAMINFO and the first frame. The model adapter handles decoding.
    require(data.startswith(b"fLaC") and len(data) > 46 and data[4] & 127 == 0
            and data[5:8] == b"\0\0\x22", "invalid FLAC header")
    stream = int.from_bytes(data[18:26], "big")
    require(stream >> 44 and stream & ((1 << 36) - 1), "FLAC has no sample rate or samples")
    offset = 4
    while offset + 4 <= len(data):
        last = data[offset] & 128
        offset += 4 + int.from_bytes(data[offset + 1:offset + 4], "big")
        if last:
            require(offset + 6 <= len(data) and data[offset:offset + 2] in (b"\xff\xf8", b"\xff\xf9"),
                    "missing FLAC frame")
            return
    raise ValueError("truncated FLAC metadata")


def check_mp3(data):
    # Walk Layer III frames, including variable bitrate and common ID3 tags.
    pos = 0
    if data.startswith(b"ID3"):
        require(len(data) >= 10 and max(data[6:10]) < 128, "invalid ID3 header")
        pos = 10 + (10 if data[5] & 16 else 0)
        pos += sum(byte << shift for byte, shift in zip(data[6:10], (21, 14, 7, 0)))
    end = len(data) - (128 if data[-128:-125] == b"TAG" else 0)
    rates = (44100, 48000, 32000)
    high = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
    low = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
    frames = 0
    while pos + 4 <= end:
        head = int.from_bytes(data[pos:pos + 4], "big")
        version, layer, bitrate, rate = head >> 19 & 3, head >> 17 & 3, head >> 12 & 15, head >> 10 & 3
        require(head >> 21 == 2047 and layer == 1 and version != 1 and 0 < bitrate < 15
                and rate < 3, "invalid MP3 frame")
        hz = rates[rate] // {3: 1, 2: 2, 0: 4}[version]
        size = (144000 * high[bitrate] if version == 3 else 72000 * low[bitrate]) // hz
        pos += size + (head >> 9 & 1)
        frames += 1
    require(frames and pos == end, "empty or truncated MP3")


def check_wav(data):
    require(len(data) >= 12 and int.from_bytes(data[4:8], "little") + 8 <= len(data),
            "truncated WAV container")
    try:
        with wave.open(io.BytesIO(data), "rb") as sound:
            require(sound.getframerate() > 0, "invalid WAV sample rate")
            count = sound.getnframes()
            # wave rounds the frame count down. Request one more to expose partial samples.
            frames = sound.readframes(count + 1)
            require(count and len(frames) == count * sound.getnchannels() * sound.getsampwidth(),
                    "empty, truncated or partial WAV frames")
            require(not re.search(rb"RIFF....WAVE|C2PA|jumb", frames, re.DOTALL),
                    "embedded container or metadata in WAV samples")
    except (EOFError, RuntimeError, wave.Error) as exc:
        raise ValueError("invalid PCM WAV") from exc


CHECKS = {".wav": check_wav, ".flac": check_flac, ".mp3": check_mp3}


def snapshot(manifest):
    """Keep source material out of the lock. Pin each transcript to its recording."""
    root = manifest.parent.resolve()
    clips, files, seen = [], {}, set()
    for row in benchmark.rows(manifest):
        key = row["id"]
        require(key not in files, f"duplicate ID {key}")
        require(benchmark.reference(row)["source"] == "human", f"{key} needs a human reference")
        name = benchmark.identifier(row, "audio")
        parts = name.split("/")
        require(parts[0] == "audio" and len(parts) > 1 and "\\" not in name
                and not {"", ".", ".."}.intersection(parts), f"{key} needs a path under audio/")
        path = root / name
        require(path.resolve().is_relative_to(root / "audio") and path.is_file(),
                f"{key} has no local recording under audio/")
        ext = path.suffix.lower()
        require(ext in CHECKS, f"{key} needs WAV, FLAC or MP3")
        data = path.read_bytes()
        try:
            CHECKS[ext](data)
        except ValueError as exc:
            raise ValueError(f"{key} — {exc}") from exc
        audio, text = digest(data), digest(row["reference"].encode())
        require(audio not in seen, f"{key} repeats a recording")
        require(row.get("audio_sha256", audio) == audio, f"{key} audio checksum mismatch")
        require(row.get("reference_sha256", text) == text, f"{key} reference checksum mismatch")
        clips.append(dict(id=key, audio_sha256=audio, reference_sha256=text))
        files[key] = path
        seen.add(audio)
    return dict(version=1, manifest_sha256=digest(manifest.read_bytes()), clips=clips), files


def dataset(manifest, freeze=False):
    lock = manifest.with_suffix(".lock.json")
    snapshot_data, files = snapshot(manifest)
    payload = encoded(snapshot_data)
    if freeze:
        with lock.open("xb") as output:
            output.write(payload)
    else:
        require(lock.read_bytes() == payload, "recordings, references or lock changed")
    return digest(payload), snapshot_data["clips"], files


def transcribe(command, clip, timeout):
    start = time.perf_counter_ns()
    try:
        result = subprocess.run([*command, str(clip)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, timeout=timeout, check=True, shell=False)
        response = dict(hypothesis=result.stdout.decode("utf-8").strip())
    except subprocess.TimeoutExpired:
        response = dict(error="timeout")
    except subprocess.CalledProcessError as exc:
        response = dict(error="exit", returncode=exc.returncode)
    except OSError:
        response = dict(error="launch")
    except UnicodeDecodeError:
        response = dict(error="invalid_utf8")
    response["latency_ms"] = (time.perf_counter_ns() - start) / 1_000_000
    return response


def receipt_path(output):
    require(output.suffix == ".jsonl", "use a .jsonl prediction file")
    return output.with_suffix(".run.json")


def run(manifest, output, command, timeout):
    require(command and command[0], "supply an offline transcriber after --exec")
    require(math.isfinite(timeout) and timeout > 0, "timeout must be finite and positive")
    receipt = receipt_path(output)
    require(not receipt.exists(), f"existing receipt {receipt.name}")
    fingerprint, clips, files = dataset(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    identifier = uuid.uuid4().hex
    errors = 0
    with output.open("xb") as stream:
        for entry in clips:
            key = entry["id"]
            source = files[key]
            data = source.read_bytes()
            require(digest(data) == entry["audio_sha256"], f"{key} changed during run")
            with tempfile.TemporaryDirectory() as tmp:
                destination = Path(tmp) / ("clip" + source.suffix.lower())
                destination.write_bytes(data)
                result = transcribe(command, destination, timeout)
            errors += "error" in result
            stream.write(encoded(dict(id=key, run_id=identifier, **result)))
            stream.flush()
    metadata = dict(run_id=identifier, dataset_sha256=fingerprint, command_sha256=digest(encoded(command)),
                    predictions_sha256=digest(output.read_bytes()), timeout_s=timeout, clips=len(clips),
                    failures=errors)
    with receipt.open("xb") as file:
        file.write(encoded(metadata))
    require(not errors, f"{errors} failed recordings. See {output.name} for the audit.")
    return metadata


def verify_run(output, fingerprint, clips):
    info = json.loads(receipt_path(output).read_bytes(), object_pairs_hook=benchmark.unique_object)
    require(isinstance(info, dict) and info.get("dataset_sha256") == fingerprint,
            f"{output.name} belongs to a different dataset")
    require(info.get("predictions_sha256") == digest(output.read_bytes()), f"{output.name} changed")
    require(info.get("clips") == len(clips) and info.get("failures") == 0, f"{output.name} is incomplete")
    run_id = benchmark.identifier(info, "run_id")
    ids = []
    for row in benchmark.rows(output):
        require(row.get("run_id") == run_id and "error" not in row, f"{output.name} mixes runs or failures")
        benchmark.prediction(row)
        benchmark.milliseconds(row, "latency_ms")
        ids.append(row["id"])
    require(ids == [entry["id"] for entry in clips], f"{output.name} IDs differ from the lock")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("freeze", "verify", "run", "score"):
        sub = actions.add_parser(action, allow_abbrev=False)
        sub.add_argument("manifest", type=Path)
        if action == "run":
            sub.add_argument("output", type=Path)
            sub.add_argument("--timeout", type=float, default=30, help="seconds per clip")
            sub.add_argument("--exec", dest="command", required=True, nargs=argparse.REMAINDER,
                             help="trusted command and arguments. The runner appends the audio path.")
        if action == "score":
            sub.add_argument("outputs", type=Path, nargs="+")
            sub.add_argument("--country")
            sub.add_argument("--language")
            sub.add_argument("--category", choices=benchmark.CATEGORIES)
            sub.add_argument("--average", choices=benchmark.AVERAGES, default="pooled")
            sub.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "run":
            print(json.dumps(run(args.manifest, args.output, args.command, args.timeout), indent=2))
            return
        fingerprint, clips, _ = dataset(args.manifest, args.action == "freeze")
        if args.action != "score":
            print(f"{len(clips)} recordings · SHA-256 {fingerprint}")
            return
        receipts = [verify_run(output, fingerprint, clips) for output in args.outputs]
        scores = benchmark.report(args.manifest, args.outputs, None, country=args.country,
                                  language=args.language, category=args.category, average=args.average)
        if args.json:
            scores["runs"] = {p.stem: info for p, info in zip(args.outputs, receipts)}
            print(json.dumps(scores, indent=2, allow_nan=False))
        else:
            benchmark.display(scores)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
