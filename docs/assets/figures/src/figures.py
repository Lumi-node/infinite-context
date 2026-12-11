#!/usr/bin/env python3
"""README figures for infinite-context, built with figkit (copied beside this file).

Run from anywhere:  python3 docs/assets/figures/src/figures.py
Writes <name>-light.svg and <name>-dark.svg into docs/assets/figures/.

The words match the HAT README (github.com/Lumi-node/HAT): sessions, documents,
chunks, the mean of each, and the beam.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figkit import Fig  # noqa: E402

OUT = HERE.parent


def flow() -> Fig:
    """The concept figure: one question going through the system."""
    f = Fig(
        800, 352,
        "One question goes through the system. The question is embedded as 384 numbers. "
        "HAT searches the stored history, where every message was embedded when it was "
        "added, and finds the few chunks that match. Those chunks, as text, and the "
        "question are placed in the local model's context window, and the model, run by "
        "Ollama, writes the answer. The rest of the history never reaches the model.",
    )
    f.box(24, 34, 220, 64, "Question",
          "What was causing the Kubernetes pods to crash?", kind="soft", id="q")
    f.box(276, 34, 150, 64, "Embed", "all-MiniLM-L6-v2", id="emb")
    f.box(458, 34, 150, 64, "Search (HAT)", "session, document, chunk", id="hat")
    f.link("q", "emb")
    f.link("emb", "hat")

    # the stored history: many chunks, a few of them match
    f.group(640, 20, 136, 150, "stored history", id="hist")
    lit = {(1, 5), (3, 1), (5, 4)}
    for r in range(6):
        on = {c: "accent" for c in range(7) if (r, c) in lit}
        f.cells(652, 42 + r * 19, 112, 14, 7, on, gap=3)
    f.arrow((608, 66), (638, 66), _ends=("hat", "hist"))

    # the context window: the question and the retrieved chunks, room to spare
    f.group(24, 200, 400, 92, id="win")
    f.tag(408, 219, "the model's context window", anchor="end")
    xs = f.cells(40, 226, 368, 30, 10, {0: "soft", 1: "accent", 2: "accent", 3: "accent",
                                        **{i: "ghost" for i in range(4, 10)}})
    f.text(xs[0], 278, "question", "note", "middle")
    f.text(xs[2], 278, "retrieved chunks", "note", "middle")
    f.arrow((xs[0], 98), (xs[0], 224), dashed=True, _ends=("q", "win"))
    f.arrow((708, 170), (xs[2], 224), via=[(708, 186), (xs[2], 186)], accent=True,
            label="the best few chunks, as text", label_at=(456, 180, "middle"),
            _ends=("hist", "win"))

    f.box(458, 214, 150, 64, "Local model", "run by Ollama", id="llm")
    f.box(640, 214, 136, 64, "Answer", id="ans")
    f.arrow((424, 246), (456, 246), _ends=("win", "llm"))
    f.link("llm", "ans")

    f.text(24, 330, "The model reads only its context window: the question and the chunks the "
           "search returned.", "say")
    return f


def missed() -> Fig:
    """Why a planted fact can be missed: its document's mean is about something else."""
    f = Fig(
        780, 262,
        "A question matches one planted fact in document B, but the other nine messages of "
        "document B are filler about something else, so the mean of document B ranks below "
        "the mean of document A. Document A is opened and its messages compared; document B "
        "is not opened, and the planted fact is never compared.",
    )
    f.box(24, 96, 170, 56, "question", "about one planted fact", kind="soft", id="q")
    f.box(236, 38, 232, 56, "Document A", "its mean is closer to the question", id="a")
    f.box(236, 154, 232, 56, "Document B", "its mean is set by nine filler messages", id="b")
    f.link("q", "a", a_at=0.3)
    f.link("q", "b", a_at=0.7, dashed=True)

    f.tag(502, 40, "opened: messages compared")
    f.cells(502, 51, 254, 30, 10)
    f.tag(502, 156, "not opened: never compared")
    xs = f.cells(502, 167, 254, 30, 10, {i: ("accent" if i == 6 else "ghost") for i in range(10)})
    f.arrow((468, 66), (500, 66), _ends=("a",))
    f.arrow((468, 182), (500, 182), dashed=True, _ends=("b",))
    f.text(xs[6], 215, "the planted fact", "note", "middle")

    f.text(24, 248, "One message unlike its neighbours barely moves their mean, so its "
           "document can rank outside the beam.", "say")
    return f


FIGURES = {
    "question-flow": flow,
    "missed-fact": missed,
}

if __name__ == "__main__":
    for name, fn in FIGURES.items():
        print(fn().save(OUT / name))
