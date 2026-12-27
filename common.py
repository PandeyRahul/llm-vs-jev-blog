"""Shared pieces: ticket loading, the question wording, and one call to each kind of model."""
import json
import os
import time
from pathlib import Path

import ollama
import requests

ROOT = Path(__file__).parent
# Fixed address: OLLAMA_HOST may be 0.0.0.0 (a listen address), which Windows clients cannot connect to.
llm = ollama.Client(host="http://127.0.0.1:11434")
JEV_URL = os.environ.get("JEV_URL", "https://api.typesafe.ai/v1/systemone")
JEV_MODEL = "jev-latest"
NOUL_CUTOFF = 0.5  # Jev returns P(urgent); at or above this we call it urgent

# Both sides get exactly the same wording.
DEPT_QUESTION = "Which department should handle this support ticket?"
DEPARTMENTS = {
    "billing": "Charges, refunds, invoices, payment methods, billing details",
    "technical": "Bugs, errors, outages, login or security problems, how to use the product",
    "sales": "Pricing questions, plans, demos, new purchases, contracts, partnerships",
}
URGENT_QUESTION = "Is this ticket urgent?"
URGENT_TRUE = "Needs action today: an outage, a security incident, a hard deadline, or money being lost now"
URGENT_FALSE = "Can wait for the normal queue without serious harm"

SCHEMA = {
    "type": "object",
    "properties": {
        "department": {"type": "string", "enum": list(DEPARTMENTS)},
        "urgent": {"type": "boolean"},
    },
    "required": ["department", "urgent"],
}
SYSTEM = (
    "You classify support tickets. Reply with JSON only.\n"
    f"department: {DEPT_QUESTION}\n"
    + "".join(f"- {k}: {v}\n" for k, v in DEPARTMENTS.items())
    + f"urgent: {URGENT_QUESTION}\n- true: {URGENT_TRUE}\n- false: {URGENT_FALSE}"
)


def load_tickets():
    lines = (ROOT / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_key():
    """Read the key from the environment, or from .env. Never printed or saved."""
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "TYPESAFE_API_KEY":
                key = value.strip().strip("\"'")
    return key or None


def ask_llm(model, text, think=None):
    """think=None keeps the model's own default; False switches reasoning off."""
    t0 = time.perf_counter()
    r = llm.chat(
        model=model,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        format=SCHEMA,
        options={"temperature": 0},
        think=think,
    )
    ms = (time.perf_counter() - t0) * 1000
    raw = r.message.content or ""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    dept, urgent = data.get("department"), data.get("urgent")
    return {
        "department": dept,
        "urgent": urgent,
        "valid": dept in DEPARTMENTS and isinstance(urgent, bool),
        "latency_ms": ms,
        "output_tokens": r.eval_count,
        "thinking_chars": len(r.message.thinking or ""),
        "raw": raw,
    }


_session = requests.Session()


def ask_jev(key, text, max_retries=6):
    """latency_ms is the successful attempt only; total_ms also includes retries and backoff."""
    body = {
        "model": JEV_MODEL,
        "state": text,
        "questions": {
            "department": {"type": "choice", "instructions": DEPT_QUESTION, "criteria": DEPARTMENTS},
            "is_urgent": {
                "type": "noul",
                "instructions": URGENT_QUESTION,
                "criteria": {"true": URGENT_TRUE, "false": URGENT_FALSE},
            },
        },
    }
    start = time.perf_counter()
    retries = []
    while True:
        t0 = time.perf_counter()
        resp = _session.post(JEV_URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=60)
        ms = (time.perf_counter() - t0) * 1000
        if resp.status_code in (429, 529) and len(retries) < max_retries:
            try:
                wait = float(resp.headers.get("retry-after", ""))
            except ValueError:
                wait = 2 ** len(retries)
            retries.append({"status": resp.status_code, "wait_s": wait})
            time.sleep(wait)
            continue
        break
    if not resp.ok:
        raise RuntimeError(f"Jev HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    dept = data["answers"]["department"]
    noul = data["answers"]["is_urgent"]["noul"]
    return {
        "department": dept["choice"],
        "urgent": noul >= NOUL_CUTOFF,
        "valid": dept["choice"] in DEPARTMENTS and isinstance(noul, (int, float)),
        "latency_ms": ms,
        "total_ms": (time.perf_counter() - start) * 1000,
        "confidence": dept["confidence"],
        "probabilities": dept["probabilities"],
        "noul": noul,
        "input_tokens": data["usage"]["input_tokens"],
        "model_version": data["model"],
        "retries": retries,
    }


# Free, open zero-shot classifiers (MIT licence). They are NOT Jev; they are the same kind of tool:
# they cannot write text, only score how well each given statement fits the ticket.
CLASSIFIERS = {
    "deberta-base": "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
    "deberta-large": "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
}
DEPT_STATEMENTS = {k: f"This support ticket is about: {v[0].lower() + v[1:]}." for k, v in DEPARTMENTS.items()}
URGENT_STATEMENTS = [f"This support ticket {s[0].lower() + s[1:]}." for s in (URGENT_TRUE, URGENT_FALSE)]
_loaded = {}


def ask_classifier(name, text):
    """Runs on the CPU. confidence is the top department's probability, which is not Jev's confidence formula."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if name not in _loaded:
        path = CLASSIFIERS[name]  # downloaded from Hugging Face on first use
        _loaded[name] = (AutoTokenizer.from_pretrained(path),
                         AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval())
    tok, model = _loaded[name]
    t0 = time.perf_counter()
    statements = [*DEPT_STATEMENTS.values(), *URGENT_STATEMENTS]
    with torch.inference_mode():
        batch = tok([text] * len(statements), statements, return_tensors="pt", padding=True)
        fit = model(**batch).logits[:, 0]  # label 0 = "entailment", i.e. the statement fits
        probs = torch.softmax(fit[: len(DEPARTMENTS)], 0).tolist()
        p_urgent = torch.softmax(fit[len(DEPARTMENTS):], 0)[0].item()
    ms = (time.perf_counter() - t0) * 1000
    probabilities = dict(zip(DEPARTMENTS, probs))
    dept = max(probabilities, key=probabilities.get)
    return {
        "department": dept,
        "urgent": p_urgent >= NOUL_CUTOFF,
        "valid": True,  # it can only ever return one of the given labels
        "latency_ms": ms,
        "confidence": probabilities[dept],
        "probabilities": probabilities,
        "noul": p_urgent,
    }
