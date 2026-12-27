"""A fast model (Jev or a free classifier) answers first; if its department confidence is below the threshold, ask the local LLM instead.

python router.py --first deberta-base --threshold 0.6 --llm qwen3:4b@nothink
"""
import argparse
import statistics

from common import CLASSIFIERS, ask_classifier, ask_jev, ask_llm, load_key, load_tickets

p = argparse.ArgumentParser()
p.add_argument("--threshold", type=float, required=True)
p.add_argument("--llm", default="qwen3:4b", help="add @nothink to switch reasoning off")
p.add_argument("--first", default="jev", choices=["jev", *CLASSIFIERS])
a = p.parse_args()

key = load_key()
if a.first == "jev" and not key:
    raise SystemExit("router: not run (no key)")
model, _, flag = a.llm.partition("@")
think = False if flag == "nothink" else None
ask_first = (lambda text: ask_jev(key, text)) if a.first == "jev" else (lambda text: ask_classifier(a.first, text))
tickets = load_tickets()
ask_first(tickets[0]["text"])  # warm-up, not counted
ask_llm(model, tickets[0]["text"], think)

correct, sent, times = 0, 0, []
for i, t in enumerate(tickets):
    ans = ask_first(t["text"])
    ms, conf, who = ans["latency_ms"], ans["confidence"], a.first
    if conf < a.threshold:
        ans, who, sent = ask_llm(model, t["text"], think), a.llm, sent + 1
        ms += ans["latency_ms"]
    ok = ans["department"] == t["department"]
    correct += ok
    times.append(ms)
    print(f"#{i:02d} conf {conf:.2f} -> {who:<18} {ans['department']} {'ok' if ok else 'MISS (' + t['department'] + ')'} {ms:.0f} ms")
n = len(tickets)
print(f"\nthreshold {a.threshold}: {sent}/{n} sent to LLM, department accuracy {correct}/{n} = {correct / n:.0%}, "
      f"median {statistics.median(times):.0f} ms")
