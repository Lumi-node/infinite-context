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

FIGURE 9: Query Flow Sequence

Technical sequence diagram on dark background (#0d1117). Four vertical swim lanes labeled "User", "Embedder", "HAT Index", "Ollama". Horizontal arrows showing flow: "1. Query" from User to Embedder, "2. Embed" to HAT Index, "3. Beam Search", "4. Top-K Context" to Ollama, "5. Generate", "6. Response" back to User. No timings. Clean UML-style, time flows downward.
