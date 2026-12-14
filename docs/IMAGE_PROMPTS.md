# Image Prompts for Infinite Context

Technical documentation visuals for the HAT (Hierarchical Attention Tree) paper and GitHub repository.

---

## Global Context (Prepend to ALL prompts)

Copy this block before every image generation prompt for visual consistency:

```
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
```

---

## 1. Hero Figure - HAT Architecture Overview

**Use:** README hero, paper Figure 1

**Prompt:**
```
Technical diagram on dark background (#0d1117). Left side: input arrow with label "Query". Center: three stacked horizontal rounded rectangles connected by vertical arrows. Top box labeled "Embed (sentence-transformers)", middle box labeled "HAT Beam Search" with cyan highlight, bottom box labeled "Context Injection". Right side: output arrow with label "Response". Clean vector style, thin white lines, cyan accent color for highlights. Minimal, no decorations.
```

---

## 2. HAT Tree Structure Diagram

**Use:** "How It Works" section, paper Figure 2

**Prompt:**
```
Technical tree diagram on dark background (#0d1117). Single root node at top labeled "Index". Three large circular nodes on second level connected to root, each labeled "Session". Each session connects to 3-4 medium circular nodes labeled "Document". Each document connects to 5-6 small circular nodes labeled "Chunk". All connections are thin straight lines. Top level cyan, middle level lighter blue, bottom level white. Side annotation: "beam search". Clean geometric style.
```

---

## 3. Beam Search Visualization

**Use:** Algorithm explanation, paper Figure 3

**Prompt:**
```
Technical diagram on dark background (#0d1117). Three horizontal rows of circles showing beam search pruning. Top row labeled "Sessions": 8 circles, 3 highlighted in cyan, 5 grayed out. Middle row labeled "Documents": 12 circles beneath highlighted sessions, 3 highlighted, rest grayed. Bottom row labeled "Chunks": 15 small circles, top 5 highlighted with cyan connecting to output arrow. Right side annotations: "beam_width=10", "top-k=5". Bottom text: "Compared: every session, the documents of kept sessions, the chunks of kept documents". Clean vector style.
```

---

## 4. Complexity Comparison Chart

**Use:** Performance section, paper Figure 4

**Prompt:**
```
Do not generate this figure. A chart is plotted from data in the repository, never drawn by an image model, and the repository has no measurement for this one: no run times HAT against a flat index over a range of index sizes.
```

---

## 5. Accuracy Comparison Bar Chart

**Use:** Benchmark section, paper Table 1 visualization

**Prompt:**
```
Do not generate this figure. A chart is plotted from data in the repository, never drawn by an image model, and the repository has no measurement for this one: no run compares HAT with semantic search or with the most recent messages.
```

---

## 6. Centroid Update Diagram

**Use:** Technical deep-dive, paper Section 3.2

**Prompt:**
```
Technical diagram on dark background (#0d1117). Three-level tree structure. Bottom level shows a new node being added with a "+" symbol, labeled "Chunk embedding". Dotted cyan arrows flow upward to parent node labeled "Document centroid", then to grandparent labeled "Session centroid". Each node shows a small vector representation (3-4 horizontal bars). Formula displayed: "c_new = (c_old * (n-1) + e_new) / n". Note at bottom: "Incremental O(1) update". Clean technical illustration style.
```

---

## 7. Context Window Extension Diagram

**Use:** Stats highlight, social media

**Prompt:**
```
Do not generate this figure. Dividing the text stored by the model's context window measures how much text can be searched, not how much the model reads or understands, so it is not a context extension.
```

---

## 8. System Components Diagram

**Use:** Architecture documentation, README

**Prompt:**
```
Technical block diagram on dark background (#0d1117). Four rounded rectangles in 2x2 grid connected by bidirectional arrows. Top-left: "Ollama (LLM)". Top-right: "sentence-transformers (Embeddings)". Bottom-left: "HAT Index (Memory)". Bottom-right: "CLI/API (Interface)". Center hub label: "InfiniteContext". Each block different shade of blue/cyan. Clean software architecture diagram style.
```

---

## 9. Query Flow Sequence Diagram

**Use:** Technical documentation, paper Figure 5

**Prompt:**
```
Technical sequence diagram on dark background (#0d1117). Four vertical swim lanes labeled "User", "Embedder", "HAT Index", "Ollama". Horizontal arrows showing flow: "1. Query" from User to Embedder, "2. Embed" to HAT Index, "3. Beam Search", "4. Top-K Context" to Ollama, "5. Generate", "6. Response" back to User. No timings. Clean UML-style, time flows downward.
```

---

## 10. Memory File Format Diagram

**Use:** Developer documentation

**Prompt:**
```
Technical diagram on dark background (#0d1117). Vertical stack of rectangles representing .hat file structure (see src/adapters/index/persistence.rs). Top section (small): "Header (32 bytes): magic HAT, version, dimensions, container count, root id". Large middle section: "Containers: id, level, timestamp, child ids, centroid". Small section: "Active session and document (32 bytes)". Bottom (small, dashed): "Router weights (optional)". Byte offset markers on left side. Title: ".hat binary format". Note: "Message texts are kept beside it in <path>.texts.json". Binary/hex aesthetic with clean lines.
```

---

## 11. Benchmark Results Dashboard

**Use:** Benchmark section, paper results

**Prompt:**
```
Technical dashboard on dark background (#0d1117). 2x2 grid of panels. Do not generate this figure. Charts and recorded numbers belong in tables and charts plotted from the files in the repository (README, Results), not in a generated image.
```

---

## 12. Local-First Privacy Diagram

**Use:** Privacy messaging, README

**Prompt:**
```
Technical diagram on dark background (#0d1117). Center: computer icon labeled "Your machine". Inside dotted circle boundary: database icon labeled "Memory", brain icon labeled "LLM", document icons labeled "Data". Outside boundary: cloud icons with red X marks, labeled "No cloud required". Bottom tagline: "Runs on your machine". Clean iconographic style, cyan accents.
```

---

## 13. Model Compatibility Matrix

**Use:** Compatibility section

**Prompt:**
```
Technical hub diagram on dark background (#0d1117). Central node labeled "HAT Index". Surrounding node "Ollama" connected by a cyan line, and beyond it model names: "gemma3:1b", "phi4" (the models in the recorded runs) and "other Ollama models" in gray, dashed, as untested. Clean network/hub diagram style.
```

---

## Generation Notes

**Naming Convention:**
```
fig01_hat_architecture.png
fig02_tree_structure.png
fig03_beam_search.png
fig04_complexity_comparison.png
fig05_accuracy_comparison.png
fig06_centroid_update.png
fig07_context_extension.png
fig08_system_components.png
fig09_query_flow.png
fig10_file_format.png
fig11_benchmark_dashboard.png
fig12_local_privacy.png
fig13_model_compatibility.png
```

**Dimensions:**
- README figures: 1200x600px (2:1 ratio)
- Paper figures: 1600x900px (16:9 ratio)
- Social/thumbnail: 1280x720px (16:9 ratio)

Place all images in `/docs/images/` directory.
