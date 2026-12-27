"""Run every ticket 3 times per model and save each raw call.

python jev_vs_llm_bench.py qwen3:4b gemma4:e2b deberta-base deberta-large
Add "jev" to the list if you have a TypeSafe key with credit.
Add @nothink to a local model to switch its reasoning off: qwen3:4b@nothink
"""
import json
import subprocess
import sys

from common import CLASSIFIERS, ROOT, ask_classifier, ask_jev, ask_llm, llm, load_key, load_tickets

RUNS = 3
RESULTS = ROOT / "results"


def slug(name):
    return name.replace(":", "-").replace("@", "-")


def bench(name, tickets):
    if name == "jev":
        key = load_key()
        if not key:
            print("jev: not run (no key)")
            return
        ask = lambda text: ask_jev(key, text)
    elif name in CLASSIFIERS:
        ask = lambda text: ask_classifier(name, text)
    else:
        model, _, flag = name.partition("@")
        ask = lambda text: ask_llm(model, text, think=False if flag == "nothink" else None)

    print(f"\n=== {name}: warm-up call (not counted)")
    warm = ask(tickets[0]["text"])
    print(f"warm-up {warm['latency_ms']:.0f} ms")
    local_llm = name != "jev" and name not in CLASSIFIERS
    if local_llm:
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, encoding="utf-8").stdout
        (RESULTS / f"ollama_ps_{slug(name)}.txt").write_text(ps, encoding="utf-8")
        print(ps)

    with open(RESULTS / f"raw_{slug(name)}.jsonl", "w", encoding="utf-8") as out:
        for run in range(1, RUNS + 1):
            for i, t in enumerate(tickets):
                row = {"model": name, "ticket": i, "run": run}
                try:
                    row.update(ask(t["text"]))
                except Exception as e:  # keep the failure as data
                    row.update(department=None, urgent=None, valid=False, latency_ms=None,
                               error=f"{type(e).__name__}: {e}"[:600])
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                ok = row["department"] == t["department"] and row["urgent"] == t["urgent"]
                ms = f"{row['latency_ms']:.0f} ms" if row["latency_ms"] is not None else row["error"]
                print(f"run {run} #{i:02d} {'ok  ' if ok else 'MISS'} {row['department']}/{row['urgent']} {ms}")
    if local_llm:
        llm.generate(model=name.partition("@")[0], prompt="", keep_alive=0)  # free the GPU for the next model


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["qwen3:4b@nothink", "gemma4:e2b@nothink", "qwen3:4b", "gemma4:e2b", *CLASSIFIERS]:
        bench(name, load_tickets())
