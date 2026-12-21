# Run a model on fixed recordings

Use Python 3.9 or newer. The runner uses the standard library and reads local files. Bring a trusted offline transcription command. To try the workflow first with disposable silence and a stub, run `python3 -m unittest test_recordings.LocalRecordings.test_cli_smoke_and_rescore`.

## 1. Pin the recordings

Keep the dataset outside the code checkout. Download one revision with its `manifest.jsonl`, `manifest.lock.json` and `audio/` folder. Materialize the files locally so audio paths stay inside the dataset. Compare the printed SHA-256 with the digest from the publisher.

```sh
python3 recordings.py verify ../dataset/manifest.jsonl
```

For a new set, start with the [reference fields](USAGE.md#bring-your-own-transcripts) and add a relative `audio` path. This line illustrates the format.

```json
{"id":"ng-01","audio":"audio/ng-01.wav","reference_source":"human","reference":"The train leaves at six.","country":"NG","language":"en-NG","category":"scripted"}
```

Check each transcript against the recording before marking it human. Use one unique ID per recording. Preserve switched phrases using `languages` and `switches`. If supplied, `audio_sha256` covers the file bytes and `reference_sha256` covers the original UTF-8 text without an added newline.

```sh
python3 recordings.py freeze ../dataset/manifest.jsonl
```

Freeze writes a new lock beside the manifest. It pins the manifest bytes and each audio and transcript pair. A correction needs a new revision and lock. Publish the digest alongside that revision so another person can verify the same inputs.

Checks cover PCM WAV frames, FLAC metadata and the first frame marker, and MP3 Layer III frame lengths. The adapter still needs to decode the audio. Check audio quality, embedded metadata, speaker coverage and permission to share separately.

## 2. Transcribe

Replace `python3 transcribe.py` with your command. Put all adapter arguments after `--exec`. The runner appends one temporary path named `clip.wav`, `clip.flac` or `clip.mp3`. Write only the transcript to standard output as UTF-8 and exit with status zero. An empty transcript counts as missed words. Use a nonzero exit code for a failed request.

```sh
python3 recordings.py run ../dataset/manifest.jsonl ../runs/model-a.jsonl \
  --timeout 30 --exec python3 transcribe.py
```

The runner passes the audio bytes unchanged under a neutral filename. It sends no clip ID, source name, transcript or language hint. Commands run directly without a shell and inherit your local permissions and environment. Use an adapter you trust. The runner cannot enforce network isolation.

The output contains each clip ID, transcript, elapsed milliseconds and run ID. Timing starts at process launch and includes model startup through completion. It excludes staging. Compare systems under the same launch conditions. A first streaming word needs its own timer.

The companion `model-a.run.json` records checksums, timeout, clip count and failures. Keep the adapter version, model revision, hardware and settings with your experiment. Timeouts, launch failures, invalid UTF-8 and nonzero exits are recorded per clip. The runner finishes the list and returns a failure if any clip failed. Retry under a fresh file name.

## 3. Rescore without rerunning a model

```sh
python3 recordings.py score ../dataset/manifest.jsonl ../runs/model-a.jsonl
python3 recordings.py score ../dataset/manifest.jsonl \
  ../runs/model-a.jsonl ../runs/model-b.jsonl --language en --json
```

The default score pools reference words across clips. For an equal-weight mean across tests, include a `test` label on each reference before freezing and pass `--average tests` to `score`.

Scoring checks the lock, saved predictions and receipts before applying [the scoring rules](USAGE.md#interpret-the-scores). It refuses incomplete runs, changed predictions and mismatched revisions. Keep the lock and receipts from the original run. Checksums detect changes relative to those files. They cannot establish who supplied the data.
