# Research Manifest — stacker-bot (Big Two AI, v2)

Scaffolded 2026-10-22 from the v2 architecture plan. Order and aims: plan §1 and §5, decision log 2026-12-07 (long-term order).

## Architecture file
- `~/personal-os/projects/big-two-ai/architecture-plan.md` — scope, home rules (§2), rules of evidence (§3), process (§4), milestones (§5), starting hypotheses (§6)

## Authority documents
- Google Doc "Big 2 home rules" (fileId `1NvB8_AtI1AE5mEok7IZvD-BL4wWUM_K-fqo22PHViOo`) — the rules; wins over plan §2 on conflict, except where `docs/stage-plans/engine_rules.md` "Rules confirmed with Nate" rules otherwise (that section wins)
- `~/os/knowledge/frameworks/research-standards.md` — process, decision-log and notebook formats
- `~/os/knowledge/frameworks/research-code-standards.md` — code style

## Frozen rules
Plan §3, verbatim. Reopening one needs a decision-log entry naming it and the evidence.
1. **Sealed test deals.** Per config, generated and hashed before any training. Never touched for tuning or exploration. Fresh for v2: v1's sets were seen.
2. **Seeds.** Training seeds 0–2 are test seeds, used only in confirm runs. Exploration and tuning use seeds ≥ 10. Fresh for v2.
3. **Ladder gate.** Random → greedy (lowest legal) → scripted heuristic → approximate exploitability (best-response trained against the frozen policy). Each rung: 1v3, CI lower bound > 0. A fail is reported; no rescue.
4. **Evaluation.** Duplicate deals, all seat rotations, paired per-deal differences, 95% bootstrap CI. Formats 1v3 (primary), 2v2 adjacent, 2v2 opposite, 3v1. N fixed from measured variance before any claim. ≥3 seeds behind any claim; report mean ± spread, never best seed.
5. **Pre-register before confirm.** Hypothesis, metric, N, seeds and budget go in the decision log before a confirm run starts. Exploration needs no pre-registration and makes no claims.
6. **Negative results are kept** and reported. No training trick is reported without an ablation win against the vanilla version.

Process rules (moved here from plan §4, 2026-10-22):
- **Explore → pre-register → confirm, per milestone.** Explore: dev deals, seeds ≥ 10, one seed per arm, anything goes; findings logged as `Finding:` entries, no claims. Pre-register: one decision-log entry per confirm (rule 5), written with Nate. Confirm: sealed deals, test seeds, ≥3 seeds, outcome logged pass or fail. Forking-paths risk (Henderson et al. 2018) bites confirms only.
- **Budget:** every run estimate = training + eval, each from a 2-minute probe on the target box, re-estimated before launch; eval N × formats × seat rotations written out; overruns logged with real hours.
- **Stage size:** a stage ends with a check that fails if the code is wrong; one that runs long is split, not pushed. Stage plans are written only when their milestone is reached.
- **Naming:** nothing tracked in git carries a bare milestone number.
- Who writes code and pacing: `/research-partner` (Claude writes each piece, Nate checkpoints it).

## Slug map (research-standards §7)
| Milestone | Slug family | Done when |
|---|---|---|
| M0 | `engine` | any config deals, enumerates legal moves, plays to 2nd place; rules suite passes; deterministic replay from seed |
| M1 | `baselines`, `harness` | sealed deals hashed; random/greedy/heuristic agents; heuristic beats greedy 1v3, CI lower bound > 0 |
| M2 | `characterization` | measured move counts, pass rate, deal-luck share, σ → N, decisions/s laptop + teapot |
| M3 | `specialist_explore` | a net beats random then greedy on dev deals; "no learning signal" is a Tier-1 stop; exploration findings logged |
| M4 | `specialist` | pre-registered config, 3 test seeds, ladder once on sealed deals |
| M4.5 | `specialist_analysis` | diagnostic only (dev deals, no claims): the agreed question list is answered by plots and tables in `results/specialist_analysis/`, and the ExIt targets are named |
| M4.6 | `llm_play` | exploration (dev deals, no claims): Claude plays 4p1d through the agent contract; paired 1v3 vs heuristic and the M4 specialist with CI; every reply logged. Sealed comparison only after pre-registration |
| M5 | `belief_search` | PIMC / IS-MCTS at 1×–64× forward cost vs raw policy, paired CI; H1 gain > 0 at ≥16× |
| Phase A | `specialist_levers` | a stronger specialist: match-aware check, then a rival-hand aux head (match-aware play if the check clears 1 pp; longer training maybe); picked at the review 2026-12-08; closed 2026-12-28 |
| Phase A (arms) | `specialist_arms` | explore: an ExIt arm (from the 300M net) and a match-aware arm (from scratch) are each read against their own control by a pass rule set before the run, and bomb waste is rechecked on the new nets before any bomb arm; winners go into a pre-registered final on seeds 0–2; every outcome recorded, win or loss; added 2026-12-10, rewritten 2026-12-23; closed 2026-12-28, no arm won |
| Phase A (check before the ExIt arm) | `mistake_replay` | diagnostic only (dev deals, no claims): the pre-set reading rule is applied to the recoverable points per hand of the site's v0.1 net, and the ExIt arm is opened or not; added 2026-12-21 |
| Phase A (check before bomb training) | `bomb_timing` | diagnostic only (dev deals, no claims): the pre-set reading rule is applied to the points v0.1 gains per bomb hand when it is made to hold its bomb, and bomb training is opened or not; added 2026-12-22 |
| M6 (explore) | `generalist_explore` | exploration (dev deals, seeds ≥ 10, no claims): MLP and transformer generalist arms, size and lr curves, processes 1–3, history arm; picks logged |
| M6 | `generalist` | pre-registered report-only table over six configs: MLP generalist, transformer generalist, 4p1d specialist (zero-shot off 4p1d), 3 test seeds, paired CI |
| M7 | `dashboard` | stackerbot.org serves the strongest model through the net sidecar (replaced GitHub Pages, 2026-12-01) |
| M8 | `writeup` | preprint-shaped, nulls included |

Candidate, not yet in the map: `llm_tune` (open-weight LLM fine-tune; as the generalist, or on 4p1d vs the specialist with zero-shot transfer). Enters at the generalist decision point after Phase A (Phase A closed 2026-12-28; the approach is not chosen yet). M6 rows above are option (i), the RL generalist.

## Paths
- Sealed deals + hashes: `data/sealed-deals/<config>/` (tracked)
- Dev deals: regenerated from seed, `data/dev-deals/` (gitignored)
- Results tables and plots: `results/<slug>/` (tracked); the script that made each lives in `scripts/`. Inside it (from the stage 5 close): `runs/<run>/` holds every file scoring one training run, `checks/` the mutation records and probes; arm lists, plots and verdict/width tables stay at the top. `evaluate_agents.run_results_dir` is the one place the layout is defined
- Nate's logged decisions (heuristic tuning): `data/human-play/` (tracked; JSONL, one line per decision)
- Runs, checkpoints, logs: `runs/<slug>/<run-name>/` (gitignored)
- Scratch: `scratch/` (gitignored)
- Teapot mirror: `/teapot/cs152/individual/nseluga/stacker-bot/` (world-readable, nothing sensitive)

## Progress tracker
- URL: https://claude.ai/artifact/1ns4oafUytsgLv6i6815rH (Nate ticks steps; agents read only)

## Decision log
- Path: `docs/decision-log.md`

## Lab notebook
- Path: `docs/lab-notebook.md`

## Stage plans
- Path: `docs/stage-plans/<slug>.md`, one per slug, a section per step. Written when the milestone is reached, from `~/os/skills/research-partner/stage-plan-template.md`; rules in that skill, "Stage plans"

## Library area
- Path: `~/os/knowledge/library/big-two-ai/`

## Domain sanity questions
Who must believe a result: an ML interviewer or reviewer who has read Henderson et al. 2018.
- Were the test deals sealed and hashed before the model that is being evaluated saw any training?
- Are seeds 0–2 absent from every exploration and tuning run?
- Is the comparison paired on duplicate deals with all seat rotations, and is the CI a bootstrap over per-deal differences?
- Does the claim rest on ≥3 seeds, reported as mean ± spread?
- Was the exploitability rung reported as approximate and self-referential, never as "beats external agents"?
- Did the run estimate count eval, and what were the real hours?
- Does every reported trick have an ablation against vanilla?
- Does the full card order (rank, suit, deck) hold in every comparison, including good copy > bad copy of the same card?
- Is a multi-run legal only as 3+ consecutive ranks at the same count per rank? Bomb-sized groups (quads with 1 deck, 5+ of a kind with 2) may form a multi-run and stay bombs on their own; 6-7 on lead works at every group size; multi-runs may end K-A-2.
- Does a pass lock the seat for the rest of the round, bombs included, and is the round leader barred from passing?

## Review bar
- Henderson et al. 2018 (Deep RL that matters); Agarwal et al. 2021 (statistical precipice); Colas et al. 2018 (how many seeds)
- Zha et al. 2021 (DouZero) for the DMC and duplicate-deal evaluation protocol
