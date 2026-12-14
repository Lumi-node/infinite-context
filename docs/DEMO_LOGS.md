# Recorded demo runs

Runs recorded in January 2026, each run once, on generated conversations.

The first run indexed 375,000 generated chunks (11.3 million tokens by the estimate of 30
per chunk) and asked four questions. A question was counted as correct when the retrieved
chunks came from conversations on the topic asked about, not when one particular message
was found. The script for that run is not in this repository.

---

## Test Configuration

```
Index Statistics:
  Sessions:        500
  Documents:       25,000
  Chunks:          375,000
  Total Tokens:    11,300,128
  Dimensions:      384
  Build Time:      36.77 seconds

Models Tested:
  gemma3:1b   (8K native context  -> 1,413x extension)
  phi4        (16K native context ->   706x extension)
```

---

## Real Chat Transcript: Machine Learning Query

**Query:** "What insights about neural networks and attention mechanisms came from our machine learning discussions?"

**Context Retrieved:** 10 chunks from sessions [465, 465, 465, 195, 195, 225, 225, 225, 225, 225]

```
╔══════════════════════════════════════════════════════════════════╗
║  RETRIEVAL STATS                                                 ║
╠══════════════════════════════════════════════════════════════════╣
║  Total indexed:        11,300,128 tokens                         ║
║  Retrieval time:       28.18 ms                                  ║
║  Sessions searched:    500                                       ║
║  Retrieved from:       Sessions 195, 225, 465                    ║
║  Accuracy:             CORRECT (machine learning topic)          ║
╚══════════════════════════════════════════════════════════════════╝
```

### gemma3:1b Response (248ms generation)

> According to the retrieved context, the key insights about neural networks and attention mechanisms came from the machine learning discussions centered around:
>
> * **Careful consideration of trade-offs is essential for success.**
> * The discussions emphasized how attention mechanisms improve model performance.

### phi4 Response (1,784ms generation)

> From our machine learning discussions, several key insights regarding neural networks and attention mechanisms emerged:
>
> 1. **Attention Mechanisms**: Both sessions 465 and 195 highlighted discussions about attention mechanisms in neural networks. These mechanisms are crucial for enhancing the model's ability to focus on relevant parts of the input...

---

## Real Chat Transcript: Software Architecture Query

**Query:** "Summarize what we learned about microservices and event sourcing in software architecture."

**Context Retrieved:** 10 chunks from sessions [361, 361, 361, 361, 361, 361, 61, 61, 301, 301]

```
╔══════════════════════════════════════════════════════════════════╗
║  RETRIEVAL STATS                                                 ║
╠══════════════════════════════════════════════════════════════════╣
║  Total indexed:        11,300,128 tokens                         ║
║  Retrieval time:       27.92 ms                                  ║
║  Sessions searched:    500                                       ║
║  Retrieved from:       Sessions 61, 301, 361                     ║
║  Accuracy:             CORRECT (software architecture topic)     ║
╚══════════════════════════════════════════════════════════════════╝
```

### gemma3:1b Response (213ms generation)

> According to the retrieved context, the discussion on microservices highlighted the importance of careful consideration of trade-offs when designing software architecture. Specifically, the context emphasizes that this careful consideration is crucial for success.

### phi4 Response (1,775ms generation)

> Based on the retrieved context from Session 361, Doc 49, our discussion on microservices highlighted several important aspects of software architecture:
>
> 1. **Trade-offs**: A key takeaway is that careful consideration of trade-offs is essential for success when implementing a microservices architecture...

---

## Real Chat Transcript: Database Query

**Query:** "What were the key points about database indexing and query optimization?"

**Context Retrieved:** 10 chunks from sessions [63, 63, 197, 197, 453, 453, 453, 213, 213, 213]

```
╔══════════════════════════════════════════════════════════════════╗
║  RETRIEVAL STATS                                                 ║
╠══════════════════════════════════════════════════════════════════╣
║  Total indexed:        11,300,128 tokens                         ║
║  Retrieval time:       27.96 ms                                  ║
║  Sessions searched:    500                                       ║
║  Retrieved from:       Sessions 63, 197, 213, 453                ║
║  Accuracy:             CORRECT (databases topic)                 ║
╚══════════════════════════════════════════════════════════════════╝
```

### gemma3:1b Response (302ms generation)

> According to the retrieved context, the key points about database indexing and query optimization were:
>
> * **Careful consideration of trade-offs is essential for success.**
> * **The key insight was that careful consideration of trade-offs is essential for success.**

### phi4 Response (1,782ms generation)

> Based on the retrieved conversation history from the HAT memory system, the key points discussed in multiple sessions (62, 197, and 452) regarding database indexing are centered around the importance of trade-offs. Specifically:
>
> 1. **Indexing**: Indexing is a crucial aspect of databases that can significantly improve query performance...

---

## Real Chat Transcript: Cloud Computing Query

**Query:** "Tell me about our Kubernetes and container discussions in cloud computing."

**Context Retrieved:** 10 chunks from sessions [49, 49, 49, 49, 423, 199, 199, 199, 199, 199]

```
╔══════════════════════════════════════════════════════════════════╗
║  RETRIEVAL STATS                                                 ║
╠══════════════════════════════════════════════════════════════════╣
║  Total indexed:        11,300,128 tokens                         ║
║  Retrieval time:       27.86 ms                                  ║
║  Sessions searched:    500                                       ║
║  Retrieved from:       Sessions 49, 199, 423                     ║
║  Accuracy:             CORRECT (cloud computing topic)           ║
╚══════════════════════════════════════════════════════════════════╝
```

### gemma3:1b Response (322ms generation)

> The response to your question about Kubernetes and container discussions in cloud computing emphasized the *crucial importance of careful consideration of trade-offs* for success...

### phi4 Response (2,697ms generation)

> In our previous discussions regarding Kubernetes within the context of cloud computing, we emphasized that successful implementation requires careful consideration of trade-offs. This point was consistently highlighted across multiple sessions (Sessions 49 and 423), indicating its importance in understanding containerization...

---

## Aggregate Performance Summary

| Metric | gemma3:1b | phi4 |
|--------|-----------|------|
| Native context | 8,000 tokens | 16,000 tokens |
| Text stored (estimate) | 11,300,128 tokens | 11,300,128 tokens |
| Avg retrieval time | 27.98 ms | 28.13 ms |
| Questions whose results came from the topic asked about | 4 of 4 | 4 of 4 |
| Avg generation time | 271 ms | 2,009 ms |

The stored text divided by the context window (1,413 for gemma3:1b) measures how much text
can be searched, not how much the model reads or understands.

---

## What was recorded

1. An index of 375,000 chunks was built in 36.77 s and searched in about 28 ms per question.
2. For all four questions the retrieved chunks came from conversations on the topic asked
   about. Whether a single planted message would be found was not tested in this run.
3. The same index was used with gemma3:1b and phi4.
4. Whether the answers were better than without the retrieved text was not measured.

---

## Reproducing these results

The script for the 375,000-chunk run (`hat_ollama_integration.py`) is not in this
repository, so that run cannot be repeated from it. The command-line benchmark below times
an index of random vectors; it does not check whether the results are right.

```bash
infinite-context bench --chunks 375000
```

---

## Command-line benchmark (January 2026)

```bash
$ infinite-context bench --chunks 100000

╔══════════════════════════════════════════════════════════════════╗
║                         RESULTS                                  ║
╠══════════════════════════════════════════════════════════════════╣
║  Indexed chunks:                                          100000 ║
║  Sessions:                                                  1000 ║
║  Documents:                                                10000 ║
║  Build time:                                            846.38ms ║
║  Avg query time:                                         0.52 ms ║
╚══════════════════════════════════════════════════════════════════╝

Estimated capacity: 3,000,000 tokens
```

0.52 ms per query over 100,000 random 384-dimensional vectors, one fixed query run 100
times. "Estimated capacity" is the number of chunks times 30. The vectors are random, so
this measures time only.

---

## LongBench table (conditions not recorded)

A table on THUDM/LongBench. The number of questions, the scoring and the script are not
recorded, so it cannot be checked or repeated:

| Dataset | HAT R@1 | Flat R@1 | HAT Speedup |
|---------|---------|----------|-------------|
| hotpotqa | **93.0%** | 92.0% | **3.92x** |
| qasper | 19.0% | 19.0% | **3.12x** |
| narrativeqa | 30.0% | 32.0% | **3.22x** |
| passage_retrieval_en | 54.5% | 90.0% | **5.81x** |

In this table HAT's R@1 is within 2 points of flat search on three datasets and lower on
passage_retrieval_en (54.5% against 90.0%).

---

## Realistic question answering (January 2026)

Ran `realistic_demo.py` with 500 conversations, 25,000 messages, 750K tokens.
Questions are natural things a developer would actually ask:

```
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

### Sample Questions & Results

| Question | Found? | Rank | Detail Correct? |
|----------|--------|------|-----------------|
| "What did we do to fix the React error about undefined properties?" | YES | 1 | YES (optional chaining) |
| "How much did we speed up the Python script?" | YES | 1 | Partial |
| "What was causing the Kubernetes pods to crash?" | YES | 1 | YES (OOMKilled) |
| "How long was the downtime during PostgreSQL migration?" | YES | 1 | YES (15 minutes) |
| "What rate limit did we set for the API?" | YES | 1 | YES (1000 requests) |
| "What F1 score did the sentiment model achieve?" | YES | 1 | YES (0.91) |
| "What password hashing did we upgrade to?" | YES | 1 | YES (bcrypt) |
| "How much did we reduce frontend build time?" | YES | 1 | YES (45 seconds) |

All 8 conversations were found at rank 1, and 7 of 8 answers contained the expected
detail. One run; recorded in `realistic_demo_20260112_144744.json`.

---

## Try It Yourself

### Docker
```bash
docker pull andrewmang/infinite-context
docker run -it andrewmang/infinite-context
```

### Hugging Face Spaces (No Install)
Visit: [huggingface.co/spaces/Lumi-node/infinite-context](https://huggingface.co/spaces/Lumi-node/infinite-context)
(a Python re-implementation of HAT; it shows retrieved passages and runs no model)

### Local Install
```bash
git clone https://github.com/Lumi-node/infinite-context
cd infinite-context
cargo build --release
./target/release/infinite-context bench --chunks 100000
```
