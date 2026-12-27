"""Turn results/raw_*.jsonl into tables, the router sweep and the charts. Makes no model calls.

python analyze.py
"""
import argparse
import collections
import json
import math
import os
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from common import CLASSIFIERS, DEPARTMENTS, ROOT, load_tickets

RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
PRICE = 0.042  # USD per million input tokens, standard rate
FAST = {"jev", *CLASSIFIERS}  # models that pick an answer instead of writing one
BG, LLM, JEV, INK = "#f4ecdc", "#e4572e", "#17a398", "#2b2622"


def vote(values):
    return collections.Counter(values).most_common(1)[0][0]


def p95(xs):
    xs = sorted(xs)
    return xs[math.ceil(0.95 * len(xs)) - 1]  # nearest rank


def summarise(name, rows, tickets):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["ticket"]].append(r)
    n = len(tickets)
    final = {i: (vote([r["department"] for r in by[i]]), vote([r["urgent"] for r in by[i]])) for i in range(n)}
    dept = [final[i][0] == t["department"] for i, t in enumerate(tickets)]
    urg = [final[i][1] == t["urgent"] for i, t in enumerate(tickets)]
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    s = {
        "model": name, "calls": len(rows), "errors": sum("error" in r for r in rows),
        "dept_acc": sum(dept) / n, "urgent_acc": sum(urg) / n,
        "both_acc": sum(a and b for a, b in zip(dept, urg)) / n,
        "valid_rate": sum(r["valid"] for r in rows) / len(rows),
        "consistency": sum(len({(r["department"], r["urgent"]) for r in by[i]}) == 1 for i in range(n)) / n,
        "latency_ms": {"min": min(lat), "median": statistics.median(lat), "p95": p95(lat), "max": max(lat)},
        "confusion": {t: {p: sum(tk["department"] == t and final[i][0] == p for i, tk in enumerate(tickets))
                          for p in [*DEPARTMENTS, None]} for t in DEPARTMENTS},
        "wrong": [{"ticket": i, "text": t["text"], "true": [t["department"], t["urgent"]], "answered": list(final[i]),
                   **({"confidence": [r.get("confidence") for r in by[i]], "p_urgent": [r.get("noul") for r in by[i]]}
                      if name in FAST else {})}
                  for i, t in enumerate(tickets) if not (dept[i] and urg[i])],
    }
    if name == "jev":
        tok = sum(r.get("input_tokens", 0) for r in rows)
        s.update(input_tokens=tok, cost_usd=tok * PRICE / 1e6,
                 model_versions=sorted({r["model_version"] for r in rows if "model_version" in r}),
                 retries=sum(len(r.get("retries", [])) for r in rows))
    elif name not in FAST:
        s.update(median_output_tokens=statistics.median(r.get("output_tokens") or 0 for r in rows),
                 calls_with_thinking=sum((r.get("thinking_chars") or 0) > 0 for r in rows))
    return s


def sweep(jev, llm, tickets):
    """Each (ticket, run) pair is one routed request: 60 in total."""
    other = {(r["ticket"], r["run"]): r for r in llm}
    out = []
    for step in range(11):
        th, sent, ok, times = step / 10, 0, 0, []
        for j in jev:
            if "error" in j:
                continue
            ans, ms = j, j["latency_ms"]
            if j["confidence"] < th:
                ans, sent = other[j["ticket"], j["run"]], sent + 1
                ms += ans["latency_ms"] or 0
            ok += ans["department"] == tickets[j["ticket"]]["department"]
            times.append(ms)
        out.append({"threshold": th, "sent_to_llm": sent / len(times), "dept_acc": ok / len(times),
                    "median_ms": statistics.median(times)})
    return out


def style(ax, title, sub):
    ax.set_facecolor(BG)
    ax.figure.set_facecolor(BG)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK, pad=30)
    ax.annotate(sub, (0, 1), xytext=(0, 12), xycoords="axes fraction", textcoords="offset points", fontsize=10.5, color=INK)
    ax.tick_params(colors=INK, labelsize=12, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b8ad99")


def charts(raw, stats, points, chosen, sub, first):
    out = RESULTS / "charts"
    out.mkdir(parents=True, exist_ok=True)
    names = list(raw)
    colour = lambda n: JEV if n in FAST else LLM

    fig, ax = plt.subplots(figsize=(8, 1.8 + 1.1 * len(names)), dpi=200)
    for y, n in enumerate(names):
        xs = [r["latency_ms"] for r in raw[n] if r["latency_ms"] is not None]
        ax.scatter(xs, [y + ((k * 7) % 11 - 5) * 0.035 for k in range(len(xs))], s=38, color=colour(n),
                   alpha=0.65, edgecolor=BG, linewidth=0.6)
        med = statistics.median(xs)
        ax.plot([med, med], [y - 0.28, y + 0.28], color=INK, lw=2)
        ax.text(med, y - 0.33, f"median {med:,.0f} ms", ha="center", fontsize=11, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.6)
    ax.set_xlabel("milliseconds per ticket (log scale)", fontsize=12, color=INK)
    ax.grid(axis="x", color="#ddd2bd", lw=0.8)
    ax.set_axisbelow(True)
    style(ax, "Time to classify one ticket", sub)
    fig.tight_layout(); fig.savefig(out / "latency.png"); plt.close(fig)

    metrics = [("dept_acc", "Department"), ("urgent_acc", "Urgent"), ("both_acc", "Both correct")]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.0 + 0.75 * len(names)), dpi=200, sharey=True)
    for ax, (key, label) in zip(axes, metrics):
        for y, n in enumerate(names):
            v = next(s for s in stats if s["model"] == n)[key] * 100
            ax.barh(y, v, height=0.5, color=colour(n))
            ax.text(v + 2, y, f"{v:.0f}%", va="center", fontsize=13, color=INK)
        ax.set_xlim(0, 125); ax.set_xticks([]); ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        style(ax, "", "")
        ax.set_title(label, loc="left", fontsize=13, color=INK, pad=6)
    h = fig.get_figheight()
    fig.suptitle("Accuracy on 20 support tickets", x=0.02, y=1 - 0.15 / h, ha="left", va="top", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 1 - 0.5 / h, sub, va="top", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / h)); fig.savefig(out / "accuracy.png"); plt.close(fig)

    if points:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
        xs, ys = [p["sent_to_llm"] * 100 for p in points], [p["dept_acc"] * 100 for p in points]
        ax.plot(xs, ys, color=JEV, lw=2, marker="o", ms=8, markeredgecolor=BG)
        c = next(p for p in points if p["threshold"] == chosen)
        ax.scatter([c["sent_to_llm"] * 100], [c["dept_acc"] * 100], s=230, facecolor="none", edgecolor=INK, lw=2, zorder=5)
        ax.annotate(f"chosen threshold {chosen}", (c["sent_to_llm"] * 100, c["dept_acc"] * 100),
                    xytext=(-14 if c["sent_to_llm"] > 0.6 else 14, -26), textcoords="offset points",
                    ha="right" if c["sent_to_llm"] > 0.6 else "left", fontsize=12, color=INK)
        ax.set_xlabel("% of tickets sent to the LLM", fontsize=12, color=INK)
        ax.set_ylabel("department accuracy (%)", fontsize=12, color=INK)
        ax.set_xlim(-5, 105); ax.set_ylim(max(0, min(ys) - 10), 102)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        ax.grid(axis="y", color="#ddd2bd", lw=0.8)
        style(ax, f"Router: {first} first, LLM when unsure", sub)
        fig.tight_layout(); fig.savefig(out / "router_sweep.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--router-llm", default="qwen3:4b@nothink")
    p.add_argument("--router-first", default="deberta-base", help="model that answers first: jev, deberta-base or deberta-large")
    a = p.parse_args()
    tickets = load_tickets()
    raw = {}
    for f in sorted(RESULTS.glob("raw_*.jsonl")):
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
        raw[rows[0]["model"]] = rows
    raw = {n: raw[n] for n in sorted(raw, key=lambda n: (n in FAST, n == "jev", "gemma" in n, n))}
    stats = [summarise(n, rows, tickets) for n, rows in raw.items()]
    points, chosen = None, None
    if a.router_first in raw:
        points = sweep(raw[a.router_first], raw[a.router_llm], tickets)
        # Best accuracy first; on a tie, the lowest median latency, then the lowest threshold.
        chosen = min(points, key=lambda q: (-q["dept_acc"], q["median_ms"], q["threshold"]))["threshold"]

    env = json.loads((ROOT / "results" / "environment.json").read_text(encoding="utf-8"))
    sub = f"measured on {env['gpu'].replace('NVIDIA GeForce ', '')}{' (DeBERTa on CPU)' if set(CLASSIFIERS) & set(raw) else ''}, {env['recorded_at'][:10]}"
    charts(raw, stats, points, chosen, sub, a.router_first)
    (RESULTS / "summary.json").write_text(json.dumps(
        {"models": stats, "router_first": a.router_first, "router_llm": a.router_llm, "chosen_threshold": chosen, "sweep": points},
        indent=2, ensure_ascii=False), encoding="utf-8")

    print("| model | dept acc | urgent acc | both | valid | consistency | median ms | p95 ms | cost for 60 calls |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in stats:
        cost = f"${s['cost_usd']:.6f}" if s["model"] == "jev" else "local, $0"
        print(f"| {s['model']} | {s['dept_acc']:.0%} | {s['urgent_acc']:.0%} | {s['both_acc']:.0%} | {s['valid_rate']:.0%} | "
              f"{s['consistency']:.0%} | {s['latency_ms']['median']:,.0f} | {s['latency_ms']['p95']:,.0f} | {cost} |")
    if "jev" not in raw:
        print("| jev | not run (no key) | | | | | | | |")
    for s in stats:
        print(f"\n## {s['model']}\nlatency ms: " + ", ".join(f"{k} {v:,.0f}" for k, v in s["latency_ms"].items()))
        print({k: s[k] for k in ("calls", "errors", "input_tokens", "model_versions", "retries",
                                 "median_output_tokens", "calls_with_thinking") if k in s})
        print("\n| true \\ predicted | " + " | ".join(str(c) for c in [*DEPARTMENTS, "invalid"]) + " |\n|---|---|---|---|---|")
        for t, row in s["confusion"].items():
            print(f"| {t} | " + " | ".join(str(v) for v in row.values()) + " |")
        print("\nWrong (majority vote):")
        for w in s["wrong"]:
            print("-", json.dumps(w, ensure_ascii=False))
    if points:
        print(f"\n## Router sweep ({a.router_first} first, LLM = {a.router_llm}), chosen threshold {chosen}")
        print("| threshold | % sent to LLM | dept acc | median ms |\n|---|---|---|---|")
        for q in points:
            print(f"| {q['threshold']} | {q['sent_to_llm']:.0%} | {q['dept_acc']:.0%} | {q['median_ms']:,.0f} |")
    else:
        print(f"\nRouter sweep: not run (no answers from {a.router_first})")


if __name__ == "__main__":
    main()
