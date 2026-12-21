# African Speech Benchmarks

Compare speech recognition systems on the same recordings. Check which words change when someone switches languages, how often a model finishes, and how long a caller waits for a reply.

## Try it offline

Python 3.9 or later is enough. The examples use invented transcripts and timings. They make no network requests and require no API keys.

```sh
git clone https://github.com/ekogenie/african-speech-benchmarks.git
cd african-speech-benchmarks
python3 benchmark.py
python3 benchmark.py --country NG --language en
python3 benchmark.py --category code-switching
python3 -m unittest
```

Open [the examples](examples/README.md) and find `mix-en`. One transcript keeps the speaker’s Yorùbá phrase. The other translates it. Both may make sense, but only one preserves the switch.

## Run a comparison

| Goal | Start here |
| --- | --- |
| Compare saved transcripts without calling a model again | [Input format and scoring](USAGE.md) |
| Check a fixed set, run your own transcriber and verify the results | [Recording workflow](RECORDINGS.md) |
| Measure the gap between a caller finishing and the first spoken reply | [Paired calls](examples/calls.jsonl) |

Keep one version of the audio and human transcripts for every system. If a reviewer changes a reference, create a new version and rescore every system. Report the language, number of recordings and speakers, and whether each model received the language in advance. An English accent label describes a variety of speech. It cannot establish a speaker’s nationality or where the recording was made. Nigerian Pidgin has a separate language tag, `pcm`.

### Reading the results

Word error rate counts missing, added and substituted words per reference word. Word accuracy subtracts that percentage from 100 and groups results below 50% as `<50%`. By default, longer transcripts contribute more words. Use [`--average tests`](USAGE.md) to give each test equal weight. This averages the unrounded rates and requires a test label on each reference.

The local runner times each command through the final transcript, including startup. A streaming model’s first word, a warmed model’s final text and a voice agent’s first audible response have different clocks. Report each separately.

### Scope and licensing

The [MIT license](LICENSE) covers this repository’s original code, documentation and invented examples. Speech recordings and their transcripts stay in separately versioned datasets under their own terms. Keep private audio, model outputs and API keys out of contributions.
