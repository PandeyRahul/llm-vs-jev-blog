# LLMs vs a Free AI Model That Can't Write a Sentence — code for the blog

Code for my Medium post racing two local LLMs against two free zero-shot classifiers on 20 support tickets.

I wanted to test TypeSafe's Jev, but it needs paid credit. The DeBERTa classifiers here work on the same idea (they only choose, they can't write). They are **not** Jev, and these results say nothing about Jev.

| File | What it does |
|---|---|
| `tickets.jsonl` | 20 support tickets with the correct department and urgency. Written by Claude, not real customers. |
| `common.py` | The questions, and one call to each kind of model (Ollama, DeBERTa, Jev). |
| `jev_vs_llm_bench.py` | Runs every ticket 3 times per model. Saves each call to `results/raw_<model>.jsonl`. |
| `analyze.py` | Accuracy, latency, mistakes, router sweep and charts from the saved results. Calls no models. |
| `router.py` | `deberta-base` answers first; if it is unsure, the LLM answers. |
| `environment.py` | Saves the machine and package versions. |
| `make_playground.py`, `playground/` | The same tickets, ready to paste into the TypeSafe Playground (needs credit). |
| `results/` | The raw results behind the post. |
| `img/` | Images used in the post. |

## Results

RTX 5050 Laptop GPU (8 GB) for the LLMs, CPU for DeBERTa, 60 calls per row:

| Model | Both answers right | Median | p95 |
|---|---|---|---|
| deberta-base | 95% | 166 ms | 224 ms |
| deberta-large | 95% | 539 ms | 771 ms |
| gemma4:e2b, thinking off | 90% | 250 ms | 288 ms |
| qwen3:4b, thinking off | 100% | 301 ms | 331 ms |
| gemma4:e2b, thinking on (default) | 95% | 1,454 ms | 2,439 ms |
| qwen3:4b, thinking on (default) | 90% | 6,803 ms | 21,664 ms |

One ticket is worth 5 points, so these gaps are too small to rank the models.

## Run

```bash
pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull gemma4:e2b

# 1. charts and tables from my saved results (no models needed)
python analyze.py

# 2. run the benchmark yourself (overwrites results/raw_*.jsonl)
#    @nothink = thinking off. DeBERTa downloads on first use (about 1.2 GB for both).
python jev_vs_llm_bench.py

# 3. the router
python router.py --first deberta-base --threshold 0.6 --llm qwen3:4b@nothink
```

To add Jev, put `TYPESAFE_API_KEY=...` in a `.env` file and run `python jev_vs_llm_bench.py jev`. I have not run this against the real API.

The scripts connect to Ollama at `127.0.0.1:11434`.
