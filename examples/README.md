# Try the scoring examples

All transcripts, predictions and timings here are invented for demonstration. No recordings or model runs are included.

The 16 lines in [refs.jsonl](refs.jsonl) cover Nigerian English, Pidgin, Igbo and Yorùbá. Each language has a prepared line, an informal remark, a single speaker’s turn and a language switch. For mixed speech, `language` identifies the starting language and `switches` lists the phrases to preserve.

Compare `mix-en` in [model-a.jsonl](model-a.jsonl) and [model-b.jsonl](model-b.jsonl). One transcript keeps “ẹ wá jẹun” and the other translates it. A listener might understand both, but only the first keeps the speaker’s words.

`latency_ms` measures the wait for a transcript. [calls.jsonl](calls.jsonl) illustrates a different delay, from the end of speech to the first spoken reply. One reply is missing. Keep it in the coverage count and leave it out of the timing calculation.
