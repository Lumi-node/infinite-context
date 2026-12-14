"""
Infinite Context: chat memory for local models through Ollama.

Stores messages in a HAT index and puts the few that match a question in the
prompt. Research prototype.

Quick Start:
    from infinite_context import InfiniteContext

    ctx = InfiniteContext(model="gemma3:1b")
    ctx.add("Important information to remember")
    response = ctx.chat("What did you remember?")

Low-Level API:
    from infinite_context import HatIndex
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    index = HatIndex.cosine(384)
    text_of = {}  # HAT stores vectors and ids; keep the text yourself
    text_of[index.add(embedder.encode("text").tolist())] = "text"
    results = index.near(embedder.encode("query").tolist(), k=10)
    texts = [text_of[r.id] for r in results]
"""

__version__ = "0.1.0"

# Import from Rust core
from ._core import (
    HatIndex,
    HatConfig,
    HatStats,
    SearchResult,
    InfiniteContext as _RustInfiniteContext,
)

# High-level Python wrapper for easier usage
from .context import InfiniteContext

__all__ = [
    "InfiniteContext",
    "HatIndex",
    "HatConfig",
    "HatStats",
    "SearchResult",
]


def cli_main():
    """Run the Rust command-line tool `infinite-context` if it is on PATH.

    The wheel does not contain the Rust binary and installs no console script, so
    this is not run by `pip install`. If a script that calls this function is itself
    on PATH under the same name, it is skipped, so the function never runs itself.
    """
    import subprocess
    import sys
    import os
    import shutil

    bin_name = "infinite-context"
    if sys.platform == "win32":
        bin_name += ".exe"

    binary = shutil.which(bin_name)
    if binary and sys.argv and os.path.realpath(binary) == os.path.realpath(sys.argv[0]):
        binary = None  # that is this Python script, not the Rust binary

    if binary:
        result = subprocess.run([binary] + sys.argv[1:])
        sys.exit(result.returncode)
    else:
        print("Error: the Rust command-line tool infinite-context was not found on PATH.")
        print("Build it from the repository root:")
        print("  cargo build --release --no-default-features")
        print("  ./target/release/infinite-context --help")
        sys.exit(1)
