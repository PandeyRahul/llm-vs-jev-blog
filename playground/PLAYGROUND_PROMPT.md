# Testing Jev in the TypeSafe Playground

Open https://console.typesafe.ai/playground and log in.

It needs paid credit: with a $0.00 balance it would not run custom requests for me.

Jev is not a chatbot, so there is no chat prompt. You give it a **state** (the text) and **questions** (what to decide).

Choose model `jev-latest` if there is a choice. Do not change any wording, or the comparison with the other models stops being fair.

## Way A: everything in one go (try this first)

1. State box: paste all of `A_state.json` (20 tickets).
2. Questions: paste all of `A_questions.json` (40 questions, 2 per ticket).
3. If there is one box for a whole request, paste `A_full_request.json` instead.
4. Run it once.
5. Copy the full JSON output into a new file, `results/playground_jev_A.json`.

## Way B: one ticket at a time (if A is not possible)

1. Add the two questions from `B_questions.json`. If the Playground uses a form, make them by hand:

   **Question 1:** name `department`, type **Choice**
   - Instructions: `Which department should handle this support ticket?`
   - `billing`: `Charges, refunds, invoices, payment methods, billing details`
   - `technical`: `Bugs, errors, outages, login or security problems, how to use the product`
   - `sales`: `Pricing questions, plans, demos, new purchases, contracts, partnerships`

   **Question 2:** name `is_urgent`, type **Noul**
   - Instructions: `Is this ticket urgent?`
   - True: `Needs action today: an outage, a security incident, a hard deadline, or money being lost now`
   - False: `Can wait for the normal queue without serious harm`

2. Paste one ticket from `B_tickets.txt` as the state, without its `[00]` number. Run it.
3. Write the result in `playground/answers.csv` on the row with that ticket's number:
   - `department`: the chosen option
   - `department_confidence`: the confidence number, for example 0.87
   - `is_urgent_probability`: the Noul number, for example 0.12
4. Keep the questions, change only the ticket, and repeat for all 20.

If you can only do some tickets, go in order from `[00]` and leave the rest empty. Do not pick the interesting ones.

## Also write down

- The model version shown, for example `jev-1.14.0`
- Input tokens, if shown
- Any time shown, and whether it is for one ticket or all 20
- Whether it used credit

Take one screenshot of a finished result for the post. Make sure no API key or email address is visible in it.
