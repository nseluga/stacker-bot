# Stage plan — `llm_play`

Milestone: M4.6 `llm_play` · planned 2026-12-07 · several sittings, one stage each

Exploration only (decision log 2026-12-06 scope; 2026-12-07 order, backends, prompt): an LLM plays
4p1d through the agent contract `agent(observation, actions, rng) -> action`, scored 1v3 with the
paired harness against the heuristic and the M4 specialist (W1024). **No claims**: dev deals, seeds
≥ 10. Any sealed-deal comparison needs its own pre-registration first.

Arms: Claude Sonnet through `claude -p` on Nate's subscription ($0); an open 7–8B instruct model on a
teapot GPU through vLLM ($0, also M6's untuned base). Prompt: home rules (fixed system prompt) plus raw
public state plus numbered legal moves; no derived helpers; frozen after piece 1.
Every call is logged (JSONL), because an LLM reply does not replay from a seed.
Work: worktree `~/stacker-bot-llm-play`, branch `llm_play` off `main`. Laptop for stages 1–2;
teapot only with Nate's OK per run. Results: `results/llm_play/`; reply logs `runs/llm_play/` (gitignored).
Live play on stackerbot.org is a software add-on (web rules, never evidence), decided after stage 2.

## Stage 1 — agent core (laptop, $0)

### Goal
An LLM agent that plays any 4p1d turn through the contract, with any text-completion backend plugged
in, every call logged, and a greedy fallback, proven correct with fake backends.

### Pieces (one function each; Claude writes, Nate checkpoints)
Module `src/stacker/llm_agent.py`, tests `tests/test_llm_agent.py`.
1. `render_observation(observation, actions)` → the per-turn prompt text: own hand, table and who
   played it, passed seats, cards left per seat, finish order, full public history, legal moves as a
   numbered list. Seats named relative to the acting seat. Cards in the engine's own notation.
2. `parse_reply(text, number_of_actions)` → chosen index, or None when the reply holds no single
   in-range move number.
3. `make_llm_agent(complete, log_path)` → a contract agent. Forced turn (one legal move): no model
   call. Reply unparseable: `greedy_agent` plays, call flagged `fallback`. One JSONL line per call:
   seat, turn, prompt hash, raw reply, index, fallback, latency. Replies cached by prompt hash so a
   rerun or resume replays logged calls instead of calling again.
4. `claude_cli_complete(system_prompt, user_prompt)`: one `claude -p --model sonnet --system-prompt …
   --tools "" --json-schema {reasoning, move}` subprocess per call (reply format: decision log 2026-12-07). Preceded by a 5-minute probe in `scratch/`
   (Nate's OK first): clean JSON replies? seconds per call? share of a usage window?
   The home-rules system prompt covers all six configs (1 and 2 decks, bad copies marked ', 2-deck
   bombs of 5–8 of a kind, quads as plain patterns in 2 decks), so M6 reuses it unchanged (Nate, 2026-12-07).
5. `scripts/evaluate_llm.py`: deals from `evaluate_agents.select_deals`, scored per deal with
   `evaluate.rotation_scores` in a thread pool (real `deal_index` kept), CI by `evaluate.bootstrap_ci`;
   fields `heuristic` and W1024 (`dmc.checkpoint_agent`); resumes from the reply log; writes
   `results/llm_play/runs/<run>/` (per-deal CSV, summary JSON with fallback rate and git state).

### Check that fails if the code is wrong
`.venv/bin/pytest -q tests/test_llm_agent.py`, including: a fake backend that always answers greedy's
index gives a paired difference of exactly 0.0 on every deal against a greedy field; a fake backend
answering garbage gives fallback rate 100% and the same zeros.

## Stage 2 — Sonnet pilot (outline; planned when stage 1 passes)
Probe 10 dev deals vs the heuristic → σ, seconds per call, usage-window share → N from
`deals_needed(σ, δ)` written out with Nate → runs up the ladder from the heuristic: loses → greedy,
then random; wins → the specialist, dev seed-20 W1024 300M net (decision log 2026-12-07, fields).
Dev seed 10. Brief + `Finding:` entry; fallback rate reported beside every number.

## Stage 3 — open model on teapot (outline)
§3a pick of a 7–8B instruct model M6 can LoRA-tune on one teapot GPU. `vllm_complete` posts to vLLM's
local HTTP server with stdlib `urllib`. Shared box: `nvidia-smi` first, GPU memory capped (about 0.5),
one server, Nate's OK per run. 2-minute probe → estimate → the stage-2 dev deals.

## Stage 4 — live site (software side; decided after stage 2)
`web/net/llm_bot.py` sidecar beside `net_bot.py`, reusing `adapter.adapt`, `render_observation`,
`parse_reply`. Open: where the model runs. Droplet (1 GB, no GPU) cannot host an open model; the
personal subscription does not fit a public server. Options: a laptop-hosted private table, a paid API
with a daily cap, a hosted open-model endpoint.

**After this stage plan:** the joint review with `specialist_analysis` (decision log 2026-12-07
"Review point"); bring each arm's ladder place, fallback rate and a read of the logged reasoning.
Any LLM tuning (`llm_tune`, the M6 LLM arm) is decided there, not here.

## Outcome
Closed 2026-12-08. Stages 1–3 done; stage 4 (live site) not started, deferred to the review.
- Stage 1: agent core, tests green, the fake-backend check passed (zeros vs greedy; garbage → 100% fallback).
- Stage 2: Sonnet, 144 dev deals per field: random +0.92, greedy +0.56, heuristic −0.00, specialist −0.27; 0 fallbacks.
- Stage 3: Qwen3-8B untuned on teapot: random +0.65, greedy −0.19, heuristic −0.54; fallback < 0.1%; promise criterion met, below greedy.
- Decision log 2026-12-08 "Finding: `llm_play` ladder places". No decision taken; all go to the joint review.
