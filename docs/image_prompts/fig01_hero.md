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

FIGURE 1: Hero - HAT Architecture Overview

Technical diagram on dark background (#0d1117). Left side: input arrow with label "Query". Center: three stacked horizontal rounded rectangles connected by vertical arrows. Top box labeled "Embed (sentence-transformers)", middle box labeled "HAT Beam Search" with cyan highlight, bottom box labeled "Context Injection". Right side: output arrow with label "Response". Clean vector style, thin white lines, cyan accent color for highlights. Minimal, no decorations.
