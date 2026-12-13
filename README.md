# AI Support Desk (verified replies)

A support desk for a small online shop. The Claude API drafts replies to customer
emails, and a second model call checks every factual sentence against the shop's
policies, the customer's order and basic EU consumer rules. A claim that cannot be
supported is corrected or replaced by an honest handover, and a human agent approves
every reply. All shop data (Larkspur Home & Kitchen) is fictional.

## Key features
- Drafter with citations: every claim in a draft cites its source, such as `[RET-4]` or `[ORDER]`.
- Verifier with code checks: the model labels each claim, and code checks quotes, numbers, dates and deadlines.
- Rule-based correction or handover: wrong sentences are corrected, and unsupported ones become "a colleague will check this".
- Human approval: the review app shows each reply with its status; an agent approves, edits or escalates it.
- Mock mode: saved responses make the app, demo and tests run without API costs.

## Results
- Planted errors: 30 of 30 caught.
- Natural errors: 2 of 2 caught (simple judge: 0 of 2).
- Flag precision: 82% (32 of 39 flagged sentences were real errors).
- Simple judge (one plain model call per reply, no code checks): 75% precision at
  USD 0.010 per reply, against USD 0.073 per reply for the verifier.
- All judgements: [eval/results/final_judgements.csv](eval/results/final_judgements.csv).

## How it works
```mermaid
flowchart LR
    T[Customer ticket + order] --> D[Drafter<br>reply with citation tags]
    D --> V[Verifier<br>model labels + code checks]
    V --> R[Rewriter<br>rule-based]
    R -->|text changed| C[Second check<br>verifier again]
    R -->|nothing changed| H
    C --> H[Human agent<br>approve / edit / escalate]
```

## Quick start
Windows, Python 3.12:
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m flask --app app run    # review app on http://127.0.0.1:5000
python -m pytest                 # tests (always in mock mode)
```
Mock mode is the default. For live runs, set `MOCK_AI=false` and add
`ANTHROPIC_API_KEY` to `.env`.

## Project structure
```
pipeline/     drafter, verifier, rewriter, run (handle_ticket)
app/          Flask review app
shop/         fictional policies, products and orders
eval/         test tickets, planted errors, mock responses, scripts, results
tests/        pytest tests
```

## Limitations
One fictional shop, one evaluator, only 2 natural errors, and the verifier is slower
and more expensive than the drafter.
