---
title: Infinite Context
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: true
license: mit
tags:
  - retrieval
  - memory
  - llm
  - hat
---

# Infinite Context demo

Infinite Context is chat memory for local models through Ollama: it stores messages in a
HAT index (Hierarchical Attention Tree) and puts the few that match a question in the
prompt. It is a research prototype. This Space shows the retrieval step only.

## What this Space runs

`app.py` holds a Python re-implementation of HAT's beam search (beam width 10) and embeds
text with the sentence-transformers model `all-MiniLM-L6-v2`. It does not install or use
the Rust package from the GitHub repository, and no language model writes an answer: the
page shows the passages the search returns.

There are two collections to index:

- **Topic paragraphs**: 545 short paragraphs about 22 technical topics, one session per
  topic and one document per section. Each topic links to its Wikipedia article for
  further reading; the paragraphs were written for this demo and mostly do not use the
  articles' wording. The scale slider indexes every topic again, so a larger index holds
  copies of the same paragraphs.
- **Synthetic conversations**: generated chat history in which six short conversations
  (a React error, a slow Python script, crashing Kubernetes pods and three more) are placed
  among one-line status notes.

## How to use

1. Index one of the collections.
2. Ask a question, such as "What was causing the Kubernetes pods to crash?" or
   "What is machine learning?".
3. The five best passages are listed with their cosine scores. The time shown includes
   embedding the question.

## What it does not show

- Whether a model answers better with the retrieved passages.
- How often the beam search misses a passage that an exhaustive search would find.
- The speed of the Rust index.

Recorded runs of the Rust version, with their conditions, are in the
[GitHub README](https://github.com/Lumi-node/infinite-context#results).

## Links

- [GitHub](https://github.com/Lumi-node/infinite-context)
- [Docker Hub](https://hub.docker.com/r/andrewmang/infinite-context)

## License

MIT
