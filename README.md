# Infinite Context

Infinite Context keeps a long chat history outside a local language model and, for each
question, uses the [HAT](https://github.com/Lumi-node/HAT) index to find the few stored
messages closest to it and puts them in the model's prompt, through
[Ollama](https://ollama.com).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Demo: Hugging Face Space](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow.svg)](https://huggingface.co/spaces/Lumi-node/infinite-context)

**Status:** research prototype. Retrieval was recorded in three demo runs on generated
conversations ([Results](#results)): the right conversation was found for 8 of 8 questions
in one run, and 1 of 4 planted facts was found in each of the other two. Whether a model
answers better with this memory than without it has not been measured.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/question-flow-dark.svg">
    <img src="docs/assets/figures/question-flow-light.svg" alt="One question goes through the system. The question is embedded as 384 numbers. HAT searches the stored history, where every message was embedded when it was added, and finds the few chunks that match. Those chunks, as text, and the question are placed in the local model's context window, and the model, run by Ollama, writes the answer. The rest of the history never reaches the model." width="820">
  </picture>
</p>

A local model reads only what fits in its context window, a few thousand tokens for a
small one. Infinite Context keeps the history outside the model instead. Each message is
embedded (turned into 384 numbers by the sentence-transformers model `all-MiniLM-L6-v2`)
and added to a [HAT](https://github.com/Lumi-node/HAT) index, which stores it in a tree of
**sessions** (conversations), **documents** (topics within a conversation) and **chunks**
(one message each). A question is embedded the same way, HAT returns the stored messages
closest to it, and those messages, as text, go into the prompt beside the question. The
model never reads the rest of the history, so the amount of history stored is the amount of
text that can be searched, not the amount the model understands.

## Try it

### In the browser

The [Hugging Face Space](https://huggingface.co/spaces/Lumi-node/infinite-context) indexes
either short paragraphs about 22 technical topics or a generated conversation history, and
searches it. It runs a Python re-implementation of HAT
([`huggingface-space/app.py`](huggingface-space/app.py)), not this package, and shows the
passages it retrieves; no model writes an answer.

On 14 December 2026 the hosted Space still serves an older copy of that page. The older
copy calls the topic paragraphs "real Wikipedia articles" and shows "100% retrieval accuracy";
neither is supported (the paragraphs were written for the demo, and the page measures no
accuracy). The corrected page is the file linked above. Hugging Face refused the update:
it now asks for a paid plan to host a Gradio Space on free hardware.

### From source

You need Rust, Python 3.9 or later, and [Ollama](https://ollama.com/download). The Python
package is built from this repository with [maturin](https://www.maturin.rs/). It is not
on PyPI: the PyPI package named `infinite-context` is a different project, so do not
`pip install` it. On 2026-12-14 `maturin develop --release` built and installed the package
in a Python 3.12 virtual environment; the last two steps, which need Ollama, were not run
then.

```bash
git clone https://github.com/Lumi-node/infinite-context
cd infinite-context
python3 -m venv .venv
source .venv/bin/activate
pip install maturin sentence-transformers requests
maturin develop --release

ollama pull gemma3:1b    # Ollama must be running (ollama serve)
python examples/realistic_demo.py
```

[`examples/realistic_demo.py`](examples/realistic_demo.py) generates 500 conversations of 5
topics with 10 messages each: 25,000 messages. Eight of the topics are written-out
conversations (a React error, a Kubernetes outage, a database migration and five more); the
rest are one-line templated status notes. It embeds every message, builds the index, asks
one question about each of the eight conversations, and gives the five best messages to
`gemma3:1b`. The run recorded in this repository ended with:

```text
╔════════════════════════════════════════════════════════════════════════════╗
║  FINAL RESULTS                                                              ║
╠════════════════════════════════════════════════════════════════════════════╣
║  Questions asked:                                                          8 ║
║  Correct conversation:     8/8 (100%)                                        ║
║  Correct details:          7/8 (87%)                                        ║
║  Avg retrieval rank:                                                     1.0 ║
║  Avg search time:                                                    0.56ms ║
║  Total tokens searched:                                              750,000 ║
╚════════════════════════════════════════════════════════════════════════════╝
```

A question counts under "Correct conversation" when a message from the expected
conversation is among the 10 results, and under "Correct details" when the model's answer
contains an expected string, such as `OOMKilled`. "Total tokens searched" is the number of
messages times 30, an estimate. The search time is HAT's search alone, without embedding the
question or generating the answer. The eight conversations are placed at random, so another
run differs. Recorded in
[`realistic_demo_20260112_144744.json`](realistic_demo_20260112_144744.json) and
[`docs/DEMO_LOGS.md`](docs/DEMO_LOGS.md).

### Use it from Python

HAT stores vectors and ids only, so the application keeps its own map from id to text. This
is how the examples use it:

```python
from sentence_transformers import SentenceTransformer

from infinite_context import HatIndex

embedder = SentenceTransformer("all-MiniLM-L6-v2")
index = HatIndex.cosine(384)
text_of = {}  # id -> message


def remember(message):
    vector = embedder.encode(message, normalize_embeddings=True).tolist()
    text_of[index.add(vector)] = message


index.new_session()   # a new conversation
index.new_document()  # a new topic within it
remember("The pods keep crashing with OOMKilled status after about 30 minutes")
remember("Memory limits were set to 512Mi but the Java app needs at least 1Gi")
index.new_document()  # the conversation moves on to another topic
remember("We moved the nightly backup job to 02:00 so it no longer overlaps the batch run")

question = "What was causing the Kubernetes pods to crash?"
query = embedder.encode(question, normalize_embeddings=True).tolist()
context = "\n".join(text_of[r.id] for r in index.near(query, k=2))
print(context)
```

Output (run on 2026-12-14 on CPU with sentence-transformers 6.3.0 and this package built by
`maturin develop --release`):

```text
The pods keep crashing with OOMKilled status after about 30 minutes
Memory limits were set to 512Mi but the Java app needs at least 1Gi
```

To have a model answer from those messages, send them to Ollama with the question. This is
the request the examples make:

```python
import requests

prompt = f"Conversation history:\n{context}\n\nQuestion: {question}"
reply = requests.post(
    "http://localhost:11434/api/generate",
    json={"model": "gemma3:1b", "prompt": prompt, "stream": False},
    timeout=120,
)
print(reply.json()["response"])
```

`index.save("memory.hat")` writes the index to a file and `HatIndex.load("memory.hat")`
reads it back; save the id-to-text map beside it.

### The InfiniteContext class

`InfiniteContext` (in [`python/infinite_context/context.py`](python/infinite_context/context.py))
does the embedding, the id-to-text map and the Ollama request for you:

```python
from infinite_context import InfiniteContext

ctx = InfiniteContext(model="gemma3:1b")  # loads all-MiniLM-L6-v2
ctx.add("We moved the nightly backup job to 02:00 so it no longer overlaps the batch run")
ctx.add("The pods keep crashing with OOMKilled status after about 30 minutes", new_topic=True)
for text, score in ctx.retrieve("What was causing the Kubernetes pods to crash?", k=1):
    print(f"{score:.2f}  {text}")
```

Output (run on 2026-12-14 on CPU with sentence-transformers 6.3.0):

```text
0.75  The pods keep crashing with OOMKilled status after about 30 minutes
```

`retrieve()` returns `(text, score)` pairs, best first. `ctx.chat(question)` puts the
retrieved messages and the question in one prompt for the model through Ollama, then stores
the question and the reply as two more messages; it needs Ollama running and has not been
run since the fix below. Until 2026-12-14 `retrieve()`, and so `chat()`, returned the first
`k` messages ever stored, whatever the question, because the Rust code paired the i-th search
result with the i-th stored text. Each result is now mapped through its own id
([`src/adapters/memory.rs`](src/adapters/memory.rs)), tested by
[`tests/test_retrieve.py`](tests/test_retrieve.py). A memory file saved before that fix does
not record which text belongs to which chunk: `retrieve()` raises an error for it, and the
texts must be added again.

## How it works

The index is HAT: the code under [`src/adapters/index/`](src/adapters/index/) and
[`src/core/`](src/core/) is the same as in the
[HAT repository](https://github.com/Lumi-node/HAT), and the
[HAT README](https://github.com/Lumi-node/HAT#how-it-works) explains it with figures. In
short:

- **The application declares the tree.** `new_session()` starts a conversation,
  `new_document()` starts a topic within it (the `InfiniteContext` class calls this
  `new_topic()`), and `add()` stores one message as a chunk. Nothing is clustered: the tree
  is the one these calls describe.
- **Each session and document keeps the mean** of the embeddings under it, updated on every
  `add()`.
- **The search keeps the best few at each level.** It compares the question with every
  session's mean and keeps the best few (the **beam**, `max(3, k)` wide by default), then
  the documents of those sessions, then compares the messages in the kept documents one by
  one and returns the best `k`.
- **The model sees text, not vectors.** The examples join the retrieved messages and put
  them in the prompt above the question. The Rust Ollama client
  ([`src/adapters/ollama.rs`](src/adapters/ollama.rs)), used by `InfiniteContext.chat()`,
  writes them under `RETRIEVED MEMORY:` followed by the question under `USER MESSAGE:`.

Embedding happens on the Python side, with sentence-transformers. The Rust code takes
vectors and has no embedding model of its own.

## Results

Three demo runs are recorded in this repository, one run each, made on 2026-01-12 with
`all-MiniLM-L6-v2` embeddings, `gemma3:1b` through Ollama, 10 results per question and the
default beam. In each, a question counts as found when the target message (or, in the
first run, a message from the target conversation) is among the 10 results, and the five
best results are given to the model.

| Run | History | Questions | Found in the top 10 | Answer had the expected detail | Search time (mean) |
|---|---|---|---|---|---|
| [`realistic_demo.py`](examples/realistic_demo.py) | 25,000 messages; 8 written conversations among templated notes | 8 | 8, all at rank 1 | 7 of 8 | 0.56 ms |
| [`wow_demo.py`](examples/wow_demo.py) | 100,000 messages; 4 planted facts among generic notes on 15 technical subjects | 4 | 1 | 1 of the 1 found | 1.03 ms |
| [`wow_demo_v2.py`](examples/wow_demo_v2.py) | 100,000 messages; 4 planted facts among notes on the same subject as each fact | 4 | 1 | 0 of the 1 found | 0.85 ms |

Sources: [`realistic_demo_20260112_144744.json`](realistic_demo_20260112_144744.json),
[`wow_demo_results_20260112_144007.json`](wow_demo_results_20260112_144007.json),
[`wow_demo_v2_20260112_144122.json`](wow_demo_v2_20260112_144122.json). Search time is HAT's
search alone. The 100,000-message runs hold 1,000 sessions of 10 documents of 10 messages.

All three runs predate the 2026-12-14 fix to `InfiniteContext.retrieve()` described above.
They do not use that class: each script calls `HatIndex` directly and keeps its own map
from chunk id to message, so the fix does not change what they measured. They have not been
run again, because each one needs Ollama.

The first run is the case HAT is built for: each written conversation fills a whole
document, so the document's mean is about that conversation. In the other two, each planted
fact is one message in a document of ten and a session of a hundred.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/missed-fact-dark.svg">
    <img src="docs/assets/figures/missed-fact-light.svg" alt="A question matches one planted fact in document B, but the other nine messages of document B are filler about something else, so the mean of document B ranks below the mean of document A. Document A is opened and its messages compared; document B is not opened, and the planted fact is never compared." width="812">
  </picture>
</p>

The runs do not record why three facts in each were missed. The likely cause is the one
drawn above: a single message barely moves the mean of its document or session, and with 10
results the search keeps 10 of the 1,000 sessions, so a session whose mean is about other
things is never opened and the fact in it is never compared. That has not been tested: the
runs did not search the same data exhaustively to see whether the planted facts rank in the
top 10 at all. A wider beam (`HatConfig().with_beam_width(n)`) compares more of the tree, at
the cost of time.

Earlier versions of this page reported 11.3 million tokens searched in 28 ms with 100%
accuracy, and a 1,413× context extension for `gemma3:1b`. Those come from a run described
in [`docs/DEMO_LOGS.md`](docs/DEMO_LOGS.md): 375,000 chunks and four questions, each counted
as correct when the retrieved chunks came from conversations on the topic asked about. The
script for that run is not in this repository. The multiplier divided the text stored by
the model's context window: it measures how much text can be searched, not how much the
model reads or understands, and it is not used here. The same file has a LongBench table
whose number of questions, scoring and script are not recorded; it is not cited here.

**Not measured:**

- Whether answers are better with the retrieved history than with none, or than with
  another retriever: no run has a comparison arm.
- Real conversation logs: every history above was generated.
- Exhaustive (exact) search on the same data, so the share of true matches HAT missed is
  unknown.
- More than one run per setup, and any model other than `gemma3:1b`.
- The `InfiniteContext` class end to end: `retrieve()` is tested with hand-written vectors
  and was run once with real embeddings (the example above), and `chat()` has not been run
  against Ollama since the fix.

## Reference

### Python API

`from infinite_context import HatIndex, HatConfig, InfiniteContext`

| Call | What it does |
|---|---|
| `HatIndex.cosine(dims)` | A new, empty index using cosine similarity |
| `HatIndex.with_config(dims, config)` | The same, with a `HatConfig` |
| `HatConfig().with_beam_width(n)` | Sessions and documents kept per level (default 3; never fewer than `k`) |
| `HatConfig().with_temporal_weight(w)` | Mix recency into the score: 0 is similarity only (default), 1 is recency only |
| `add(embedding)` | Store a vector in the current document; returns its id (a 32-character hex string) |
| `add_with_id(id_hex, embedding)` | The same, with your own id |
| `new_session()`, `new_document()` | Start a new session, or a new document in the current session |
| `near(query, k)` | The `k` best chunks as `SearchResult` objects (`id`, `score`) |
| `consolidate()` | Recompute every mean from the stored vectors |
| `consolidate_full()` | Recompute means, then merge documents of fewer than 3 chunks into a sibling |
| `stats()`, `len(index)` | Counts of sessions, documents and chunks |
| `save(path)`, `HatIndex.load(path)` | Write the index to a file and read it back |
| `to_bytes()`, `HatIndex.from_bytes(data)` | The same, in memory |

`InfiniteContext(model="gemma3:1b")` wraps an index, the embedding model and an Ollama
client: `add(text, new_session=False, new_topic=False)`, `retrieve(query, k=5)`,
`chat(message, k=5)` (which also stores the question and the reply), `generate(prompt)`,
`save(path)` and `InfiniteContext.load(path, model=...)`, which keep the texts in
`<path>.texts.json` beside the index. The `beam_width` argument is accepted but not passed
to the index.

### Command-line tool

The Rust command `infinite-context` is built without the Python bindings, as the
[`Dockerfile`](Dockerfile) builds it:

```bash
cargo build --release --no-default-features
./target/release/infinite-context --help
```

| Command | What it does |
|---|---|
| `bench --chunks 100000` | Builds an index of random vectors (a session every 100, a document every 10) and times 100 runs of one fixed query at `k` = 10. It measures time only, not whether the results are right; its last line multiplies the chunk count by 30 as a token estimate |
| `test --model gemma3:1b` | Checks that Ollama answers |
| `models` | Lists the models Ollama has |
| `stats --memory <file>` | Counts in a saved index |
| `chat --model gemma3:1b` | Sends each line to Ollama with no memory: nothing is stored or retrieved |

`chat`, `test` and `models` take `--host` for Ollama (default `http://localhost:11434`);
none reads `OLLAMA_HOST`. One recorded `bench` run in [`docs/DEMO_LOGS.md`](docs/DEMO_LOGS.md):
100,000 chunks, built in 846 ms, 0.52 ms per query.

### Docker

An image built from this repository by
[`.github/workflows/docker.yml`](.github/workflows/docker.yml) is on Docker Hub as
`andrewmang/infinite-context` (linux/amd64; the workflow last pushed `:master` and `:latest`
on 2026-12-11). It holds the command-line tool, the Python package with CPU-only PyTorch,
and the examples, and expects Ollama on the host. In images built before 2026-12-14 the
Python package's `infinite-context` script replaced the command-line tool and started
itself over and over, so `infinite-context bench` never finished and the workflow's test
job was killed. The [`Dockerfile`](Dockerfile) now copies the Rust tool after
`pip install`, and the package no longer installs that script; no image has been built or
tested since.

```bash
docker run -it --rm --network host andrewmang/infinite-context
```

[`docker-compose.yml`](docker-compose.yml) starts Ollama beside it and builds the image
from a clone (`build: .`), so run `docker compose up -d` from the repository root. Inside it,
pass `--host http://ollama:11434` to the command-line tool.

### Repository layout

```
src/
  adapters/index/       the HAT index (the same code as the HAT repository)
  adapters/memory.rs    the index plus the stored texts, and the id-to-text mapping
  adapters/ollama.rs    Ollama client
  adapters/python.rs    PyO3 bindings: the module infinite_context._core
  core/, ports/         points, ids, similarity, and the index traits
  main.rs               the infinite-context command
python/infinite_context/  Python package and the InfiniteContext wrapper
tests/                  Python tests (test_retrieve.py, test_cli_main.py, test_core.py)
examples/               realistic_demo.py, wow_demo.py, wow_demo_v2.py and others
huggingface-space/      the browser demo
docs/DEMO_LOGS.md       recorded runs
docs/images/            figures used by earlier versions of this page
docs/assets/figures/    the figures on this page and the script that draws them
*.json                  results of the three recorded demo runs
```

[`examples/benchmark_demo.py`](examples/benchmark_demo.py) and
[`tests/test_core.py`](tests/test_core.py) import `infinite_context.core`, which does not
exist, so they fail as written. The Rust tests run with `cargo test`; CI runs
`tests/test_retrieve.py` and `tests/test_cli_main.py` against a built wheel.

## License

MIT. See [LICENSE](LICENSE). To cite the method, cite HAT: see the
[citation in its README](https://github.com/Lumi-node/HAT#citation).
