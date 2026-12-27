"""Write the text to paste into the TypeSafe Playground. Correct answers are deliberately left out."""
import json

from common import DEPARTMENTS, DEPT_QUESTION, ROOT, URGENT_FALSE, URGENT_QUESTION, URGENT_TRUE, load_tickets

out = ROOT / "playground"
out.mkdir(exist_ok=True)
tickets = load_tickets()


def pair(dept_q, urgent_q, suffix=""):
    return {
        f"department{suffix}": {"type": "choice", "instructions": dept_q, "criteria": DEPARTMENTS},
        f"is_urgent{suffix}": {"type": "noul", "instructions": urgent_q,
                               "criteria": {"true": URGENT_TRUE, "false": URGENT_FALSE}},
    }


def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


state, questions = {}, {}
for i, t in enumerate(tickets):
    ref = f"`ticket_{i:02d}`"
    state[f"ticket_{i:02d}"] = t["text"]
    questions |= pair(DEPT_QUESTION.replace("this support ticket", f"the support ticket in {ref}"),
                      URGENT_QUESTION.replace("this ticket", f"the ticket in {ref}"), f"_{i:02d}")
save("A_state.json", state)
save("A_questions.json", questions)
save("A_full_request.json", {"model": "jev-latest", "state": state, "questions": questions})
save("B_questions.json", pair(DEPT_QUESTION, URGENT_QUESTION))
(out / "B_tickets.txt").write_text("\n\n".join(f"[{i:02d}]\n{t['text']}" for i, t in enumerate(tickets)), encoding="utf-8")
(out / "answers.csv").write_text("ticket,department,department_confidence,is_urgent_probability\n"
                                 + "".join(f"{i:02d},,,\n" for i in range(len(tickets))), encoding="utf-8")
