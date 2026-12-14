CONTEXT: Technical figure for "Infinite Context" - a research prototype that keeps chat history outside a local language model, stores it in a Hierarchical Attention Tree (HAT) index, and puts the few stored messages that match a question in the model's prompt, through Ollama.

VISUAL STYLE:
- Dark mode technical illustration (#0d1117 background)
- Accent: cyan/blue (#58a6ff primary, #1f6feb secondary)
- Text/lines: white (#f0f6fc) and gray (#8b949e)
- Clean vector aesthetic, no gradients or 3D effects
- Geometric precision, aligned grids, consistent spacing

WHAT THIS PROJECT IS:
- HAT = Hierarchical Attention Tree (3-level index: Session → Document → Chunk)
- Beam search retrieval: keeps the best few sessions, then documents, then compares chunks; approximate, so a message in a session or document that is not kept is never compared
- Recorded runs (README, Results): one run found the right conversation for 8 of 8 questions; two runs over 100,000 messages found 1 of 4 planted facts each
- Sends the retrieved text and the question to a model run by Ollama; recorded runs used gemma3:1b
- Runs on the local machine; no hosted API

---

FIGURE 3: Beam Search Visualization

Technical diagram on dark background (#0d1117). Three horizontal rows of circles showing beam search pruning. Top row labeled "Sessions": 8 circles, 3 highlighted in cyan, 5 grayed out. Middle row labeled "Documents": 12 circles beneath highlighted sessions, 3 highlighted, rest grayed. Bottom row labeled "Chunks": 15 small circles, top 5 highlighted with cyan connecting to output arrow. Right side annotations: "beam_width=10", "top-k=5". Bottom text: "Compared: every session, the documents of kept sessions, the chunks of kept documents". Clean vector style.
