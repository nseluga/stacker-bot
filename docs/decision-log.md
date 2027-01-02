# Decision log — stacker-bot

Append-only. Format: research-standards §4. Findings are titled `Finding: …`.
Decisions settled before this file existed (home-only scope, DMC as the starting hypothesis,
specialist before generalist, dropping the literature variant) are recorded in the architecture
plan §0 and §6, dated 2026-10-22.

## 2026-10-24 — Agents see only public information
- **Decision:** An agent receives an `Observation`, never the `HandState`. The observation holds the agent's own hand and seat, the table play and its seat, the passed flags, cards left per seat, the finish order, the opening card, the deck count, and the full public history of (seat, action). Other hands and the aside stay hidden.
- **Alternatives:** Public information without the history: M3 needs per-seat played cards, so the agent interface would change a second time. Own hand and table only: the heuristic cannot count cards or react to a seat that is close to going out. The full `HandState`: agents can read hidden hands.
- **Rationale:** Big Two is a game of imperfect information. An agent that reads hidden hands makes every ladder result invalid. Every field in the observation is public at a real table, and the plan §6 state uses per-seat played cards and the last move per seat.
- **Reference:** None — judgment call. The game rules (plan §2) and the plan §6 state set the information; no technique is adopted.
- **Revisit if:** the M3 state needs a field that the observation does not hold.

## 2026-10-24 — Greedy baseline plays the lowest legal play
- **Decision:** Greedy sorts its legal plays by (is bomb, top card, card count) and plays the first one. Non-bombs come before bombs, then the lowest top card, then the fewest cards. When it leads, it plays its lowest single. It passes only when PASS is its only action.
- **Alternatives:** Shed the most cards when leading (v1): stronger, but it departs from "lowest legal" in plan §3 rule 3 and from the greedy in the literature. Pass instead of spending a 2 or a bomb: that is a heuristic choice, and it blurs the greedy and heuristic rungs.
- **Rationale:** Plan §3 rule 3 defines greedy as "lowest legal". The same definition as Patwa 2026 keeps this rung comparable to published work. Bombs sort last, so greedy never spends a low quad when a normal play beats the table.
- **Reference:** Patwa 2026, arXiv 2605.28863 (preprint), Appendix E.1, Algorithm 1: "return min_{a∈B} a under the simulator's combination ordering". The bombs-last order is this project's own; the source does not have home-rules bombs.
- **Revisit if:** greedy does not beat random on dev deals.

## 2026-10-24 — The M1 confirm gets its N from a dev-deal pilot
- **Decision:** Build `harness` and the agents first. Then measure σ of the per-deal 1v3 difference (heuristic − greedy) on dev deals, seeds ≥ 10, at least 1,000 deals. Set N ≈ (2.8 · σ / δ)², round it up, and cap it at the sealed set size. Nate picks δ. Then pre-register and run the confirm. M2 `characterization` reuses this σ.
- **Alternatives:** Run all of M2 before the confirm: the same measurement, but M1 stays open longer and the teapot setup comes before it is needed. Use v1's N = 10,000: it is a prior, and rule 4 requires N "from measured variance".
- **Rationale:** Rule 4 fixes N from measured variance before any claim. Under rule 3 a failed gate gets no rescue, so an underpowered confirm becomes a permanent fail. In card games the per-game variance can hide a real difference for a very long time, so a default count is not safe in either direction.
- **Reference:** Colas et al. 2018, arXiv 1806.08295 (preprint), §4.2: "one can compute β as a function of the sample size N and the effect size ε one wants to be able to detect." Conclusion: "Use larger sample size N than the one prescribed by power analysis." Burch et al., arXiv 1612.06915 (preprint), Experimental Results: "the high per-game variance of outcomes obscures the win rate even after hundreds of thousands of hands."
- **Revisit if:** the pilot σ needs an N larger than the sealed set.

## 2026-10-24 — Sealed deals are stored as card order with a sha256 hash
- **Decision:** Each sealed deal is stored as its shuffled deck order: two-hex-digit indices into `build_deck`, one line per deal, one file per config in `data/sealed-deals/<config>/`. The file's sha256 is stored beside it, and `load_sealed` checks it on every load. The per-config cap is set at `harness` piece 5.
- **Alternatives:** Store a seed per deal and regenerate. `deal` uses `rng.shuffle`, and Python does not guarantee `shuffle` across versions. A silent change would replace the test set with a different one.
- **Rationale:** Rule 1 requires a fixed, hashed test set. Stored cards give the same deals on any Python version, and the hash shows any change to the file.
- **Reference:** Python documentation, `random`, "Notes on Reproducibility" (official docs): "Most of the random module's algorithms and seeding functions are subject to change across Python versions, but two aspects are guaranteed not to change".
- **Revisit if:** the tracked files become too large for git. Then compress them and keep the hash on the decoded text.

## 2026-10-24 — Sealed cap is 50,000 deals for every config
- **Decision:** Piece 6 of `harness` seals 50,000 deals for each of the six configs at one time. That is about 47 MB of tracked text: 5.3 MB per 1-deck config and 10.5 MB per 2-deck config. Each confirm run uses the first N deals of its config, where N is pre-registered.
- **Alternatives:** 20,000 per config (about 19 MB): it covers gaps down to about 0.04 points per hand at v1's σ, which is less headroom for M5 and M6. 50,000 for 4p/1d and 20,000 for the other configs (about 22 MB): smaller, but the M6 confirms on the other configs could need the same N as 4p/1d. Seal 4p/1d now and the other configs later: under the strict reading of rule 1, all configs must be sealed before M3 training. Thus the delay gives no gain and adds a task that blocks M3.
- **Rationale:** The cap is the largest N that any confirm in the project can use, through M6. The M1 pilot measures σ for one comparison only, so it cannot set the cap. N grows with 1/δ², and the later comparisons between learned agents have smaller gaps. A cap that is too large costs only disk space, because eval cost depends on N and not on the cap. A cap that is too small forces an underpowered confirm (a permanent fail under rule 3) or a second seal (a reopening of rule 1). Space is not a constraint: the laptop has 68 GB free, and the largest file (10.5 MB) is far below GitHub's 50 MB warning. One cap for all configs keeps the code and the plan simple.
- **Reference:** Colas et al. 2018, arXiv 1806.08295 (preprint), Conclusion: "Use larger sample size N than the one prescribed by power analysis." Architecture plan §8 (v1 prior, not evidence): "N = 10,000 was needed" at δ ≈ 0.05–0.06 points per hand. At v1's σ, a cap of 50,000 covers gaps down to about 0.025 points per hand.
- **Revisit if:** a pre-registered N is larger than 50,000, or the tracked files cause problems in git.

## 2026-10-24 — The eval records one paired difference per deal, not the rotation scores
- **Decision:** `paired_differences` returns one number per deal: the test agent's mean points over the rotations minus its seats held × 3 / num_players. The per-rotation scores (which seat, which hand) are not returned or written to the results CSV.
- **Alternatives:** Also return each deal's rotation scores, so the CSV shows how the test agent did in each seat's hand. This gives more detail, but no M1 claim uses it.
- **Rationale:** Plan §3 rule 4 measures the paired per-deal difference, and the CI goes on that number. Per-rotation detail is not lost: a deal, seed and agent pair replay exactly, so a later script can recompute the rotation scores from the same inputs.
- **Reference:** None — judgment call. This is a scope choice about what to record, not a technique.
- **Revisit if:** we want to know which kinds of hands an agent is good or bad with (strong vs weak hands, holding the opening card, leading position). Then add the rotation scores, or per-seat hand features, to the per-deal output.

## 2026-10-24 — The CI is a percentile bootstrap over per-deal differences
- **Decision:** The 95% CI is a percentile bootstrap with 10,000 resamples over the per-deal paired differences (`evaluate.bootstrap_ci`).
- **Alternatives:** BCa: it covers better only at very small n, and it can fail badly (for the median, its coverage falls as n grows). A parametric t interval: it helps only at very small n. Neither gives a gain at our N.
- **Rationale:** N is 150 deals or more, where percentile and BCa coverage are close for a mean (M1 confirm, seed 0: t-interval [0.599, 0.711] vs percentile [0.602, 0.708]). Percentile is the most robust bootstrap variant across settings.
- **Reference:** Agarwal et al. 2021, arXiv 2108.13264 (NeurIPS, peer-reviewed), Fig. 6 caption, §4.1: "Percentile CIs has the best coverage while achieving a small width compared to other methods." André et al. 2026, arXiv 2601.17103 (preprint), §4.1: "Its coverage is better than percentile's in very small samples but they quickly become comparable"; §5: "the percentile bootstrap is the most robust across settings." Both shelved.
- **Revisit if:** a confirm runs with N < 50, or the per-deal differences are badly skewed.

## 2026-10-31 — Greedy breaks ties by the cards themselves
- **Decision:** When two plays share (is bomb, top card, card count), greedy plays the one whose cards are lower, compared lowest card first. Of 3♠-4♠-5♥ and 3♣-4♠-5♥ it plays 3♠-4♠-5♥.
- **Alternatives:** Take whichever play `legal_plays` lists first: also deterministic, but it would change silently if the move generator's order changed.
- **Rationale:** It extends "lowest legal" (entry 2026-10-24) to the last case it left open: spend the lowest cards. Greedy's choice then depends only on the position.
- **Reference:** none needed; a tie-break inside the rule already logged and sourced on 2026-10-24.
- **Revisit if:** never, unless the greedy definition itself is reopened.

## 2026-10-31 — Heuristic weights set from Nate's play, on Patwa's skeleton
- **Decision:** The heuristic keeps Patwa's scoring shape (each legal play scored, lowest score played, narrow pass rules) and sets its rules and weights from Nate's logged decisions on dev 4p hands vs 3 greedy seats (`data/human-play/`, tracked). Agreed to start: phases scaled to deal size (early above 10/13 of the deal, late at or below 5/13); +20 early / +10 mid / 0 late per bomb spent unless it goes out (ours: home-rules bombs are a standalone 4+ cards, cheap under Patwa's scores); Patwa's two constant late-game shifts dropped (they cannot change the chosen play); pass when the table holds a bomb unless our play goes out, to be refined by a hand-strength-after-play feature from Nate's play. Ties broken by greedy's key.
- **Alternatives:** Patwa's weights as published (hand-set, no stated basis, a different rule set); tuning weights for win rate vs greedy on dev deals (optimises for the confirm's opponent).
- **Rationale:** The rung must play soundly by a human player's standard, and Nate is the home-rules expert; expert-knowledge rules are how rule-based Big Two agents are built. Agreement with Nate is a tuning aid, not evidence: never reported, last 3 hands held out to flag overfitting to specific positions. Dev deals only; weights frozen before pre-registration, so the sealed confirm (heuristic vs greedy 1v3) is untouched.
- **Reference:** library `patwa-2026-big2-self-play-rl` (App. E.2, Alg. 2: "It scores each legal non-pass action using lightweight strategic features"). Sugiyanto, Fernando & Tai 2021, "A Rule-Based AI Method for an Agent Playing Big Two", Appl. Sci. 11(9):4206 — logged unreachable, context only, nothing rests on it (routes tried: MDPI page and PDF 403, NTUST thesis page 403; abstract reached only as a machine summary).
- **Revisit if:** the heuristic fails the ladder gate vs greedy (rule 3: reported, no rescue), or replay agreement on the held-out hands falls far below agreement on the tuning hands.

## 2026-10-31 — Heuristic is an ordered rule list from Nate's play, not weighted scores
- **Decision:** Supersedes "Heuristic weights set from Nate's play, on Patwa's skeleton" (same date). The heuristic is seven ordered rules (R1–R7); the first that applies picks the move. Derived from Nate's 58 logged decisions (hands 1000–1005). Features, all from `Observation`: plays-to-finish (fewest legal plays the hand splits into), unbeatable (no combination of unseen cards beats the play, capped by opponents' card counts), danger (fewest cards any opponent holds). R1 follow with the lowest play that does not raise plays-to-finish; R2 keep the last control card unless in danger; R3 otherwise pass to keep combos whole; R4 danger ≤ 2 cards: always act, 3 cards: act only if no combo breaks; R5 in danger, act unless another seat still to act this round could stop the threat; R6 lead the plan part holding the lowest card; R7 when every remaining part but one is unbeatable, play the unbeatable parts, then the last. Combos are never assumed safe: they are checked against unseen cards, because the greedy field only leads singles. Ties broken by greedy's key. Unbeatable ignores bombs (Nate's call): a quad is in 3.5% of 4p/1d hands and 5+ of a kind in 0.8% of 8p/2d hands (`results/baselines/bomb-rate.md`, `scripts/bomb_rate.py`, 20,000 dev deals, seed 10); counting them would call nearly every play beatable early, since any rank nobody has shown has all its copies unseen.
- **Alternatives:** Patwa's weighted sum (about 8 hand-set weights that 58 decisions cannot set); imitating Nate (human-imitation agents train on millions of games); the strongest heuristic possible (open-ended; the specialist exists for that).
- **Rationale:** The rung plays like Nate: it is tuned to his style of play, not to beat any particular field. It must clear the greedy gate (rule 3), and it later faces the RL agent (M4) and other configs (M6). Ordered rules mirror Nate's stated reasons, give one test per rule, and have no weights to guess. Nate's 1001.d7–8 passes are kept as correct play (they lose only to a singles-only field). Agreement with Nate stays a tuning aid only. The last-3 holdout is replaced because all 6 hands were read in review: Nate plays 2–3 fresh dev hands against 3 heuristic seats, a field that leads combos. Dev deals only; frozen before pre-registration.
- **Reference:** `data/human-play/hands.jsonl` (seeds 1000–1005); `scratch/review_human_play.py`; library `patwa-2026-big2-self-play-rl` (Alg. 2). Library `zha-2021-douzero-deep-monte-carlo` (DouZero's baselines are rule programs and supervised learning: "After filtering, we obtain 226,230 human expert matches."). Maia's training size — logged unreachable: McIlroy-Young et al. 2020 (arXiv 2008.10086) HTML 503, abstract gives no data sizes. Context only: the rationale stands on 58 decisions being too few to fit.
- **Revisit if:** the heuristic fails the greedy gate (rule 3: reported, no rescue), or Nate marks a disagreement in his fresh hands vs heuristic seats as *dumb*; or 3p results (bombs in 11% of 3p hands, 29% of tables) show the bomb-blind check costing games.
- **Amended 2026-11-01 (lead rules, piece 4b):** "Unbeatable" becomes *control*: a play whose estimated chance that some opponent can beat it is ≤ 0.2. Estimated by sampling (PIMC's deal step, library `solinas-2019-skat-supervised-pimc`): the unseen cards are dealt 200 times into the opponents' real hand sizes, and each sampled hand is checked with `beatable`. An exact count was rejected: it is only practical for singles; pairs need every split of each rank among 3–7 seats, and runs also need each seat's streak. Threshold set from Nate's leads: 55-66-77 at 0.12, 6-7 at 0.14 and 7-8-9 at 0.08 treated as safe; 44 at 0.42 and 77 at 0.60 not. Lead rules in order: out → R7 finish (≤ 1 loser: lead controls lowest first, loser last) → R6b danger (an opponent at 1 card: no single, or the highest if all singles) → **R8 set up the finish** (new; Nate's 1003.d4 logic: when losers ≤ single controls + 1, lead the lowest multi-card control, keeping single controls to win back the lead) → R6 lowest (lowest single that is not a control; else the part with the lowest rank). Agrees with Nate on 15/15 logged leads (`scratch/check_choose_lead.py`). Known limits: uniform sampling ignores what passes reveal; R8 assumes opponents lead singles. **Candidate R9 "split by plan"** (pick among the best split and splits with one more play by losers − single controls) is not built: no logged hand needs it. Add it if a fresh-hand move marked *dumb* would be fixed by it.
- **Amended 2026-11-02 (follow rules, piece 5):** Follow rules in order: out → danger → R1 free → R8 take the lead → R3 pass. **danger** merges R4 and R5: when an opponent with ≤ 2 cards can still act this round, play the lowest control; with no control and nobody acting between us and the threat, play our highest play. **R8** replaces R2: play the lowest control whose leftover hand still has a finish plan. **R1 free:** the leftover hand splits into strictly fewer plays, and the play is not a control. Agreement: 27/43 of Nate's follows (`scratch/check_choose_follow.py`). Rejected: "whole parts of the split only" (30/43, `scratch/try_follow_free.py`); Nate's call, keep R1 as is. danger stays at the lowest control: in 1000.d8 Q♥ was already unbeatable (only Q♣ and Q♦ unseen), so Nate's A♦ spent an ace for nothing. Known limit: the sampling ignores what passes reveal (1001.d9, 1001.d10).
- **Amended 2026-11-02 (piece 7 skipped):** Nate skips the replay script and the fresh hands vs heuristic seats (stage plan piece 7). The "*dumb* disagreement in fresh hands" trigger above therefore cannot fire. The greedy gate and the one-per-rule tests (`tests/test_heuristic.py`) remain the checks on the heuristic.

## 2026-11-02 — Finding: M1 pilot σ of the heuristic − greedy 1v3 difference is 0.366
- **Decision:** On 1,000 dev deals (4p1d, seed 11, heuristic test seat vs a greedy field), the per-deal 1v3 difference has σ = 0.366 points per hand. Mean +0.655, 95% bootstrap CI [+0.633, +0.678]. The seed-10 probe (400 deals) gives σ = 0.361 and +0.669, so σ is stable. Sanity rung greedy vs random (400 deals): +0.600 [+0.566, +0.634], σ = 0.345.
- **Alternatives:** None: a measurement.
- **Rationale:** The 2026-10-24 entry sets N from this σ. These are dev deals, so the numbers are exploration, not evidence; only the sealed confirm counts. M2 `characterization` reuses this σ.
- **Reference:** `results/baselines/4p1d_heuristic-vs-greedy_seats0_dev_n1000_seed11.{csv,json}`, the probe and sanity files beside it, and `results/baselines/pilot.png` (`scripts/plot_pilot.py`).
- **Revisit if:** the sealed confirm's σ differs from 0.366 by more than about 25%.

## 2026-11-02 — M1 confirm uses δ = 0.10 points per hand and N = 150 deals
- **Decision:** The M1 confirm must detect an edge of δ = 0.10 points per hand. Power analysis at the pilot σ gives N = (2.8 · 0.366 / 0.10)² ≈ 105. Nate rounds it up to N = 150. That is the first 150 sealed `4p1d` deals, at test seeds 0, 1 and 2, about 2 min of play (0.268 s per deal).
- **Alternatives:** δ = 0.05 (N ≈ 420, about 6 min): more power than this gap needs. δ = 0.20 (N ≈ 27): too few deals for a stable bootstrap CI. N = 105 exactly: Colas advises more than power analysis prescribes.
- **Rationale:** δ = 0.10 is about 1/6 of the pilot edge (+0.655), so the confirm keeps 80% power even if the pilot overstates the edge several times. The 2.8 multiplier is 1.96 (two-sided 5% false alarm) plus 0.84 (80% power). The cost is small at every option, so the choice is about power, not time.
- **Reference:** Colas et al. 2018, arXiv 1806.08295 (preprint), Conclusion: "Use larger sample size N than the one prescribed by power analysis." The δ itself is a judgment call: Colas gives no rule for it (2026-10-24 entry).
- **Revisit if:** the sealed confirm's σ is far above 0.366, so that N = 150 no longer gives 80% power at δ = 0.10.

## 2026-11-07 — Pre-registration: M1 confirm, heuristic vs greedy 1v3 on 4p1d
- **Decision:** Hypothesis: the heuristic beats greedy 1v3 on 4p1d (ladder gate, rule 3). Metric: mean per-deal difference in points per hand (test seat − field share, over the 4 rotations), with a 95% percentile-bootstrap CI over deals. N = 150: the first 150 sealed `4p1d` deals, the same deals at test seeds 0, 1 and 2. Pass: the CI lower bound is > 0 at every one of the three seeds. Any seed with lower bound ≤ 0 is a fail.
- **Alternatives:** One CI over the 150 deals after the 3 seeds are averaged per deal: valid, but it hides a seed that disagrees. One CI over 450 seed-deal results: rejected, because the 150 deals repeat across seeds (pseudo-replication gives a CI that is too narrow).
- **Rationale:** N = 150 is sized for one 150-deal CI (entry "M1 confirm uses δ = 0.10"), so each seed is a powered test on its own. Report: each seed's mean and CI, and the mean ± sd of the 3 seed means (rule 4, never the best seed), from `scripts/summarize_confirm.py`. Budget: about 2 min on the laptop (0.268 s per deal × 150 × 3). Run from a clean commit, so each result JSON records `uncommitted_changes: false`. Command per seed: `scripts/evaluate_agents.py --players 4 --test heuristic --field greedy --test-seats 0 --deals 150 --seed <0|1|2> --slug baselines --confirm`. The outcome is logged pass or fail; a fail ends M1 as a negative result, with no rescue (rule 3).
- **Reference:** Architecture plan §3, rules 1–5. Colas et al. 2018, arXiv 1806.08295 (preprint), via the δ/N entry above.
- **Revisit if:** never for this run: a pre-registration is fixed once a sealed deal is played.

## 2026-11-07 — Nate overrides append-only for the heuristic entry and the M1 review wording fixes
- **Decision:** The three "Amended" paragraphs inside "Heuristic is an ordered rule list…" stay as written. The M1 review's wording fixes (references, heuristic rationale, bootstrap rationale) are edited in place. Future changes to a decision go in a new entry that names the one it supersedes.
- **Alternatives:** Split each amendment into its own full entry: the same content, more text, no change to any decision.
- **Rationale:** The decision log is a working document for Nate and Claude. The amendments and fixes change wording and record decisions already made; none reopens a frozen rule.
- **Reference:** None — judgment call (process scope). M1 review, 2026-11-07, findings 4–6.
- **Revisit if:** an in-place edit ever changes a frozen rule of evidence.

## 2026-11-07 — M2 game-shape stats cover all six configs
- **Decision:** M2 `characterization` measures legal moves per turn, moves per hand and pass rate for all six configs: 3p1d, 4p1d, 5p1d, 6p2d, 7p2d, 8p2d.
- **Alternatives:** 4p1d only, with the other configs measured at M6. Rejected: the cost is small and the numbers are needed earlier.
- **Rationale:** M3 picks a history window and M6 trains a generalist over all six configs. Both need the move counts per config. Scripted agents make each config a run of minutes.
- **Reference:** None — judgment call (scope).
- **Revisit if:** a config's run takes more than about 10 minutes on the laptop.

## 2026-11-07 — M2 game-shape stats use the heuristic and greedy, each in every seat
- **Decision:** Each config is measured twice: the heuristic in all seats, then greedy in all seats. Random is not used.
- **Alternatives:** The heuristic only: one run per config, but no view of how much the numbers depend on play style. All three agents: random makes hands unrealistically long, so its numbers do not describe real play.
- **Rationale:** The heuristic plays like Nate, so it is the closest to real play. Greedy is a second, different style. The gap between the two shows how much each number depends on how the table plays.
- **Reference:** None — judgment call (measurement scope).
- **Revisit if:** the two agents give numbers so different that neither describes real play; then a net's self-play numbers at M3 replace them.

## 2026-11-07 — M2 measures σ → N for 1v3 heuristic vs greedy only
- **Decision:** M2 reports σ of the 1v3 heuristic − greedy per-deal difference on 4p1d dev deals, and an N table over δ ∈ {0.03, 0.05, 0.10, 0.20}. The 2v2 and 3v1 formats are not measured now.
- **Alternatives:** σ for all four formats now (about 13 more laptop minutes). Rejected: σ belongs to one (agent pair, format, config), so scripted-agent σ for those formats is a prior that the real agents replace.
- **Rationale:** 1v3 is the primary format and the ladder format (rules 3 and 4). Training is self-play, so the format is an eval choice only. Each M3/M4 comparison measures its own σ in a dev pilot before any claim, as M1 did (rule 4).
- **Reference:** Colas et al. 2018, arXiv 1806.08295 (preprint), Conclusion: "Use larger sample size N than the one prescribed by power analysis." (via entry "M1 confirm uses δ = 0.10").
- **Revisit if:** a claim at M3 or later uses 2v2, 3v1 or a mixed field; then that format gets its own σ pilot first.

## 2026-11-07 — M2 deal-luck share = the variance duplicate pairing removes
- **Decision:** Deal-luck share = 1 − Var(mean of the num_players rotations on one deal) / (Var(one rotation) / num_players), measured on 1v3 heuristic vs greedy, 4p1d dev deals.
- **Alternatives:** Var(per-deal mean score) / Var(one hand's score) with no pairing: mixes agent skill into "luck". An AIVAT-style value correction: needs a value function, which only exists from M3.
- **Rationale:** M1 already evaluates with rotation pairing. The share says how much of one hand's spread comes from the deal: how much pairing saves, and how noisy unpaired logs (training curves) will be.
- **Reference:** Li et al. 2021, arXiv 2012.06168 (preprint), §IV.A: "Duplicate Poker is a simple variance reduction technique that attempts to mitigate the effects of luck and is widely used in the Annual Computer Poker Competitions (ACPC)." Searched — no source defines a share formula; the formula is the project's own.
- **Revisit if:** the share comes out near 0; then pairing buys little and N planning assumes unpaired σ.

## 2026-11-07 — Finding: M2 game shape, all six configs
- **Decision:** Recorded game shape, 1,000 dev hands per config, seed 13, one agent in every seat (heuristic · greedy). Moves per hand, mean (p90): 3p1d 31.9 (39) · 60.8 (66); 4p1d 41.0 (51) · 64.6 (72); 5p1d 47.7 (62) · 64.7 (72); 6p2d 78.8 (99) · 133.2 (146); 7p2d 86.3 (109) · 133.4 (148); 8p2d 101.5 (130) · 144.8 (161). Legal actions per turn, mean (p90; max): 3p1d 14.5 (32; 844) · 6.2 (14; 259); 4p1d 6.2 (14; 180) · 4.5 (10; 67); 5p1d 4.0 (9; 63) · 3.4 (8; 40); 6p2d 10.1 (19; 1194) · 5.3 (12; 297); 7p2d 6.0 (13; 281) · 4.2 (10; 157); 8p2d 5.0 (11; 257) · 3.8 (9; 127). Pass rate (passes / decisions with PASS legal): 0.63 · 0.25; 0.66 · 0.32; 0.67 · 0.39; 0.72 · 0.37; 0.73 · 0.43; 0.75 · 0.46.
- **Alternatives:** None — measurement.
- **Rationale:** M3 inputs. A history window of about 160 moves covers the p90 hand in every config. Per-turn action scoring is usually 4–15 actions but has a heavy tail (max 1,194), so batching must handle it. The heuristic plays shorter hands and passes about twice as often as greedy; the two bracket the play styles, not the net's.
- **Reference:** results/characterization/<config>_game-shape_<agent>_dev_n1000_seed13.{csv,json}, from scripts/characterize_game.py (code uncommitted at run time; JSONs flag it).
- **Revisit if:** the net's self-play shape at M3 falls outside the heuristic–greedy range.

## 2026-11-07 — Finding: M2 deal-luck share ≈ 0 for 1v3 heuristic vs greedy
- **Decision:** Recorded on 1,000 dev 4p1d deals, seed 12: deal-luck share −0.027, σ 0.376, mean paired difference +0.673 (heuristic − greedy, points per hand). The rotation design is kept, and N stays computed from paired σ. This closes the "Revisit if: share near 0" check in "M2 deal-luck share = the variance duplicate pairing removes".
- **Alternatives:** Drop rotations and evaluate on single hands. Rejected: rotation also makes the field share (0.75) exact by putting the test agent in every seat equally often, so it removes seat bias even when it does not shrink the spread.
- **Rationale:** The heuristic's edge does not depend on its seat, so the 4 rotations of one deal vary like 4 unrelated deals, and pairing has no seat luck to cancel. σ 0.376 replicates the M1 pilot (0.366, other deals).
- **Reference:** results/characterization/4p1d_deal-luck_heuristic-vs-greedy_dev_n1000_seed12.{csv,json}, from scripts/deal_luck.py (code uncommitted at run time; the JSON flags it).
- **Revisit if:** a near-equal pilot at M3 (net vs net) gives a share above 0.3 or below −0.3.

## 2026-11-07 — Finding: M2 σ → N table, 4p1d 1v3
- **Decision:** Recorded at σ 0.376, with N = ceil((2.8σ/δ)²): δ 0.03 → 1,230 deals; δ 0.05 → 443; δ 0.10 → 111; δ 0.20 → 28. Note on "M1 confirm uses δ = 0.10": its "≈ 105" is 105.02 unrounded, so 106 deals rounded up. M1 used 150, which is above both, so the M1 outcome is unchanged.
- **Alternatives:** None — measurement.
- **Rationale:** At about 0.35 s per deal, even δ 0.03 costs about 7 laptop minutes of scripted play. Net-driven play costs more per decision, so these times are a floor.
- **Reference:** results/characterization/4p1d_sigma-to-n.csv, from scripts/sigma_to_n.py; Colas et al. 2018, arXiv 1806.08295 (preprint), §4.2: "one can compute β as a function of the sample size N and the effect size ε one wants to be able to detect."
- **Revisit if:** never as a table; each M3/M4 comparison measures its own σ in a dev pilot (entry "M2 measures σ → N for 1v3 heuristic vs greedy only").

## 2026-11-07 — Finding: M2 laptop throughput, greedy
- **Decision:** Recorded on the laptop (MacBook Air, 4 performance + 4 efficiency cores), greedy in every seat, 10 s per row, seed 14. Decisions per second at 1 / 4 / 8 processes: 4p1d 37,700 / 125,800 / 145,300; 8p2d 36,600 / 122,700 / 163,900. That is about 0.03 ms per decision per process.
- **Alternatives:** None — measurement.
- **Rationale:** The engine is not the bottleneck: a net forward pass per legal action at M3 will cost far more than 0.03 ms, so actor speed will be set by the net. The 4 performance cores scale 3.3×; the efficiency cores add only 15–35%, so about 4 actor processes is the laptop's useful limit.
- **Reference:** results/characterization/{4p1d,8p2d}_throughput_greedy_Nates-MacBook-Air-133_dev_s10_seed14.json, from scripts/throughput.py (code uncommitted at run time; the JSONs flag it).
- **Revisit if:** the net's per-decision cost at M3 comes within 10× of 0.03 ms.

## 2026-11-07 — Finding: M2 teapot throughput, greedy
- **Decision:** Recorded on teapot (AMD EPYC 7443P: 24 physical cores, 2 threads each, 48 logical CPUs; the account may use 39, which is what `nproc` reports; the JSON's `cpu_count` of 48 counts all logical CPUs). Greedy in every seat, 10 s per row, seed 14, commit `729dc32`, load average 0.23. Decisions per second at 1 / 8 / 24 / 38 processes: 4p1d 35,900 / 281,200 / 726,200 / 765,500; 8p2d 34,200 / 267,400 / 690,600 / 727,800.
- **Alternatives:** None — measurement.
- **Rationale:** Throughput scales almost linearly to 24 processes (one per physical core). The 14 extra processes up to 38 add only about 5%, since they share cores through hyperthreading. About 24 actors is teapot's useful limit, about 5× the laptop's best. A single teapot core is about as fast as a laptop core. At about 700k decisions per second the engine is far from the bottleneck; at M3 the net's per-decision cost sets the rate.
- **Reference:** results/characterization/{4p1d,8p2d}_throughput_greedy_teapot_dev_s10_seed14.json, from scripts/throughput.py.
- **Revisit if:** teapot's load is high when an M3 run launches, or its hardware changes.

## 2026-11-07 — Correction: M2 deal-luck share ≈ 0 does not mean no seat luck
- **Decision:** Corrects the Rationale of "Finding: M2 deal-luck share ≈ 0 for 1v3 heuristic vs greedy". It said pairing "has no seat luck to cancel", which is wrong. Of the pooled variance of one hand's score (0.549), seat luck — how much the seat changes the score within one deal — is 0.408 (74%), and pairing cancels it. Deal luck — some deals suit the heuristic in every seat — is 0.141, about 0.549 / 4. Pairing cannot cancel deal luck, and here it is exactly as large as averaging 4 unrelated hands would leave, so the share is ≈ 0 (−0.027). The share, σ 0.376 and the N table stand unchanged.
- **Alternatives:** None — correction of an interpretation.
- **Rationale:** The share nets two opposing effects. `deal_luck_share` now also returns seat_variance and deal_variance (law of total variance: they sum to the pooled variance) so the split is on file. This differs from the v1 prior (plan §8: pairing cancelled about half the comparison variance); v1 numbers are priors, and v1's agents and comparison differ, so no conflict with the rules of evidence. Open: whether deal luck shrinks for near-equal agents (already in the notebook's open questions).
- **Reference:** results/characterization/4p1d_deal-luck_heuristic-vs-greedy_dev_n1000_seed12.json (rerun at 729dc32 + piece 7, uncommitted; CSV byte-identical to the first run), from scripts/deal_luck.py. Found by the M2 research review (M1).
- **Revisit if:** a near-equal pair's split shows deal luck well below pooled / num_players.

## 2026-11-07 — Correction: M2 game-shape pass rates
- **Decision:** In "Finding: M2 game shape, all six configs", the 7p2d greedy pass rate is 0.42 (not 0.43) and the 8p2d heuristic pass rate is 0.74 (not 0.75): the files give 0.4246 and 0.7448. Rounding slip; no conclusion changes.
- **Alternatives:** None — correction.
- **Rationale:** Every logged number must match its file. Found by the M2 research review (M2).
- **Reference:** results/characterization/7p2d_game-shape_greedy_dev_n1000_seed13.json, results/characterization/8p2d_game-shape_heuristic_dev_n1000_seed13.json.
- **Revisit if:** never.

## 2026-11-07 — Correction: M2 teapot context was read from the terminal, not a file
- **Decision:** In "Finding: M2 teapot throughput, greedy", the 39 usable CPUs (`nproc`), load average 0.23 (`uptime`) and 24 physical cores × 2 threads (CPU model AMD EPYC 7443P) were read from Nate's teapot terminal at run time; the JSONs hold only cpu_count 48. scripts/throughput.py now records usable_cpus, the one-minute load before each row and each row's wall seconds, so later runs carry this context on file.
- **Alternatives:** Rerun the teapot sweep now with the new fields — deferred: M3 re-measures throughput with the net, which sets the real rate.
- **Rationale:** Every number needs a file. Found by the M2 research review (M3).
- **Reference:** scripts/throughput.py (piece 8); Nate's teapot session 2026-11-07.
- **Revisit if:** the M3 throughput run lacks these fields.

## 2026-11-07 — Correction: M2 σ → N table path, scope, and the 1v3-only reference
- **Decision:** (a) The σ → N table is now results/characterization/4p1d_sigma-to-n_heuristic-vs-greedy_dev_n1000_seed12.csv (scripts/sigma_to_n.py names it after its deal-luck run, piece 10); the old 4p1d_sigma-to-n.csv is removed, same numbers (1,230 / 443 / 111 / 28). (b) The table holds for heuristic vs greedy only, a pair with a large edge (+0.673); it is a planning prior, and each M3/M4 comparison measures its own σ in a dev pilot. (c) The Reference of "M2 measures σ → N for 1v3 heuristic vs greedy only" should read "None — judgment call (scope)": the Colas quote there is accurate but does not bear on measuring one format.
- **Alternatives:** None — corrections.
- **Rationale:** A table without its pair in the name would be overwritten by the next σ run and could be read as general. Found by the M2 research review (Q4, Q5).
- **Reference:** scripts/sigma_to_n.py; the table above.
- **Revisit if:** the first M3 dev pilot's σ differs from 0.376 by more than half.

## 2026-11-07 — M2 keeps seat rotation in paired evaluation
- **Decision:** Split out of "Finding: M2 deal-luck share ≈ 0 for 1v3 heuristic vs greedy", which recorded this choice inside a Finding. Paired evaluation keeps all seat rotations, and N stays computed from paired σ.
- **Alternatives:** Drop rotations and evaluate on single hands. Rejected: rotation cancels seat luck (0.408 of 0.549, see the correction entry) and makes the field share (0.75) exact by putting the test agent in every seat equally often.
- **Rationale:** Rule 4 already fixes duplicate-deal paired evaluation; this records that M2's share ≈ 0 does not argue against it. Found by the M2 research review (note: findings and choices kept apart).
- **Reference:** results/characterization/4p1d_deal-luck_heuristic-vs-greedy_dev_n1000_seed12.json.
- **Revisit if:** a pair's deal-luck share turns clearly negative (rotations then add spread).

## 2026-11-07 — Finding: M2 forced moves, choice-only pass rate, and the move-window tail
- **Decision:** Recorded on teapot at commit `29e4701` (no uncommitted code; all 12 game-shape runs and the deal-luck run rerun there, same seeds, so every earlier number reproduces exactly and the "ran on uncommitted code" review note is closed). 1,000 dev hands per config and agent, seed 13. A forced decision has one legal action.
  | config | forced share (greedy / heuristic) | choice pass rate, heuristic | choice legal mean / p90 (greedy; heuristic) | moves p99 / max (greedy; heuristic) |
  |---|---|---|---|---|
  | 3p1d | 0.24 / 0.25 | 0.44 | 7.8 / 16; 19.0 / 41 | 70 / 74; 46 / 52 |
  | 4p1d | 0.30 / 0.32 | 0.44 | 6.0 / 12; 8.6 / 17 | 78 / 83; 61 / 71 |
  | 5p1d | 0.37 / 0.38 | 0.42 | 4.9 / 9; 5.8 / 11 | 79 / 85; 78 / 90 |
  | 6p2d | 0.35 / 0.34 | 0.54 | 7.6 / 14; 14.8 / 30 | 159 / 171; 118 / 132 |
  | 7p2d | 0.40 / 0.37 | 0.53 | 6.3 / 12; 8.9 / 17 | 161 / 167; 130 / 151 |
  | 8p2d | 0.44 / 0.41 | 0.53 | 5.9 / 11; 7.7 / 14 | 176 / 189; 160 / 184 |
  Greedy's choice pass rate is 0 in every config (it passes only when forced).
- **Alternatives:** None — measurement.
- **Rationale:** Updates three M3 inputs in "Finding: M2 game shape, all six configs". (1) A quarter to two-fifths of decisions are forced and need no net forward pass. (2) On real choices a net scores about 5–19 actions on average, p90 9–41 (3p1d heuristic highest, from its large hands); this replaces "usually 4–15". (3) "The heuristic passes twice as often" compared its choices with greedy's forced passes; the fair statement is that the heuristic passes on 42–54% of turns where it could play, greedy on none. A 160-move window covers p90 everywhere but not p99 in 8p2d (176) or the longest hand (189); a window of about 190 covers every hand seen. Found by the M2 research review (Q2, Q3).
- **Reference:** results/characterization/<config>_game-shape_{greedy,heuristic}_dev_n1000_seed13.{csv,json} (summary fields forced_share, choice_pass_rate, choice_legal_mean, choice_legal_p90, moves_p99, moves_max), from scripts/characterize_game.py at 29e4701.
- **Revisit if:** M3's net plays much longer or shorter hands than these agents.

## 2026-11-08 — M3 history window starts at 15 moves; 190 is an exploration arm
- **Decision:** The M3 control net reads the last 15 moves. A 190-move window (every hand seen in M2) is a stage 5 exploration arm.
- **Alternatives:** Start at 190, with 15 as the arm. Rejected: the LSTM runs once per decision, so 190 steps cost about 13× the 15-step pass at every actor decision.
- **Rationale:** DouZero uses 15 moves. v1's window-15 vs full-hand run tied (prior, plan §8). Played-card memory sits exactly in the state grids, so the window only carries recent order.
- **Reference:** Zha et al. 2021, ICML (peer-reviewed), App. C.1: "we consider the most recent 15 moves and concatenate the representations of every three consecutive moves". The paper does not ablate the 15. Shelved: ~/os/knowledge/library/big-two-ai/zha-2021-douzero-deep-monte-carlo.md.
- **Revisit if:** the stage 5 arm at 190 beats 15 on a paired dev eval.

## 2026-11-08 — Transformer is an M3 stage 5 history-encoder arm, not an alternative to DMC
- **Decision:** DMC stays the training algorithm. A GTrXL-style transformer is tested as a replacement for the LSTM history encoder, in stage 5, after stage 4 shows the LSTM baseline learns. It is reported only with an ablation win against the LSTM (rule 6).
- **Alternatives:** Test it in stage 4 beside the LSTM. Rejected: it costs about 2× compute (v1 prior: attention ~2.2× wall-clock), and it mixes "does DMC learn" with "which encoder helps".
- **Rationale:** A hand is at most 189 moves, inside the LSTM's working range. Transformers are hard to train under RL without gating, and less sample-efficient on short memory. Plan §6: attention reopens only if an M3 arm asks for it.
- **Reference:** Ni et al. 2023, NeurIPS (peer-reviewed), §5.1: "LSTM-based agents start to falter at a memory length of 250"; §5.3: "Transformer-based agents show worse sample efficiency than LSTM-based agents". Parisotto et al. 2020, ICML (peer-reviewed), §3: "the canonical transformer is significantly difficult to optimize, often resulting in performance comparable to a random policy." Both shelved in ~/os/knowledge/library/big-two-ai/.
- **Revisit if:** stage 5 exploration shows the 190-move window helps, which would make long memory matter.

## 2026-11-08 — M3 history encoding is a padded move sequence plus a mask
- **Decision:** `encode_history` returns [H, MOVE_DIM] rows, oldest first, padded at the front, with a mask that is True for real moves. Each row is one move: relative seat one-hot, card grid, pass flag. There is no grouping of moves per step.
- **Alternatives:** DouZero's layout (3 moves concatenated per LSTM step). Rejected: it fits only an LSTM, and the transformer arm would need a second encoder.
- **Rationale:** One encoding serves the LSTM and the transformer arm, so the stage 5 comparison changes only the network.
- **Reference:** None — judgment call (interface design).
- **Revisit if:** the LSTM baseline needs grouped steps for speed.

## 2026-11-08 — M3 action pattern one-hot is factored: kind, group size, span
- **Decision:** `encode_action` spells out a play's pattern as three one-hots after its card grid and pass flag: kind (set, run, bomb; 3), cards per rank (1–8; 8), ranks spanned (1–13; 13). ACTION_DIM = 104 + 1 + 3 + 8 + 13 = 129 in every config. A 6-7 lead reads span 3, as `beats` compares it.
- **Alternatives:** (B) Kind only (3 dims); group size and span are readable from the grid. (C) One slot per (kind, group size, span) combination, 100+ dims, most of them rare. Both rejected: (A) tells the net the three fields `beats` compares, at 24 dims.
- **Rationale:** Plan §6 names a "pattern one-hot" without fixing it. Each factored block has one meaning and stays small.
- **Reference:** Zha et al. 2021, ICML (peer-reviewed): DouZero encodes an action as its card matrix only, with no pattern features. Shelved: ~/os/knowledge/library/big-two-ai/zha-2021-douzero-deep-monte-carlo.md. The factoring itself is a judgment call (feature design).
- **Revisit if:** a stage 5 arm without the pattern blocks ties or beats the control on a paired dev eval.

## 2026-11-08 — M3 state scalars and move blocks: cards left, bombs, table, last move
- **Decision:** `encode_state` (STATE_DIM = 1,984 in every config) encodes: (D1) cards left as a one-hot over 0–17 per relative slot; (D2) bombs played as a one-hot over 0–6, the last bit meaning 6 or more; (D3) the table as `encode_action(table)` (grid + pass + pattern, 129) plus a slot one-hot of who played it; (D4) each opponent's latest action this hand as grid + pass flag, all 0 before it acts.
- **Alternatives:** (D1) count ÷ 17 per slot, 8 dims: "1 card left" would be just a small number. (D2) count ÷ 13. (D3) grid only, as DouZero's most-recent-move matrix: the net would have to infer the pattern to match. (D4) grid only: "passed" and "not yet acted" would look the same.
- **Rationale:** One-hots let the net treat "about to go out" as its own case, which matters in Big Two. The table's pattern decides what can beat it. The bomb cap of 6 is a guess, since M2 did not count bombs.
- **Reference:** Zha et al. 2021, ICML (peer-reviewed): one-hot cards-left vectors and a bombs one-hot; the most recent move as a card matrix. Shelved: ~/os/knowledge/library/big-two-ai/zha-2021-douzero-deep-monte-carlo.md. D3 and D4 go beyond DouZero: judgment calls (feature design).
- **Revisit if:** stage 4 logs show hands with more than 6 bombs (raise BOMB_CAP), or a stage 5 arm with grid-only table/last-move blocks ties the control.

## 2026-11-09 — Dependencies live in pyproject.toml + uv.lock; torch 2.15.0 on Python 3.15
- **Decision:** `pyproject.toml` has a `[project]` table (numpy 2.5.4, matplotlib 3.11.2, pytest 9.1.1, torch 2.15.*) and `uv.lock` is tracked. The laptop and teapot both build the venv with `uv sync`. On teapot the uv cache is on the project disk (`UV_CACHE_DIR=/teapot/cs152/individual/nseluga/.uv-cache`), because the home quota is too small for the CUDA wheels.
- **Alternatives:** `uv pip install torch` with the version written in the stage plan only. Rejected: teapot parity would depend on memory.
- **Rationale:** One lockfile makes the two boxes match by construction. There is no `[build-system]` table, so uv installs only the dependencies and the code is still imported from `src/` by path.
- **Reference:** None — judgment call (tooling).
- **Revisit if:** teapot's driver or CUDA changes and the locked torch build stops seeing the GPUs.

## 2026-11-09 — M3 control net: DouZero-shaped, LSTM 128 + 6×512 MLP, concatenated input
- **Decision:** (D1) MLP of five 512-wide ReLU layers plus a 512 → 1 layer. (D2) LSTM hidden size 128; the history summary is its output at the last step. (D3) The MLP input is the plain concatenation [history summary ; state ; action], 2,241 wide. (D4) Padded history rows are zero and the net also multiplies history by its mask before the LSTM. (D5) `forward` sets Q of padded candidates to 0; any argmax must apply the action mask. 2,323,457 parameters.
- **Alternatives:** (D3) A separate state trunk, so the state is processed once per decision and not once per action. Deferred. (D4) Packed sequences. Rejected: they need padding at the back, and the encoding pads at the front.
- **Rationale:** The control copies the reference design so that stage 4 tests "does DMC learn here" and not a new architecture. Width, depth and hidden size are stage 5 arms. The size is inside the plan's 1–3M.
- **Reference:** Zha et al. 2021, ICML (peer-reviewed), App. C.1: "The input of the neural network is the concatenated representation of state and action." "If there are less than 15 moves historically, we use zero matrices for the missing moves." Sizes from the DouZero code (`douzero/dmc/models.py`: `nn.LSTM(162, 128, batch_first=True)`, `nn.Linear(373 + 128, 512)`, six dense layers), read through a fetch summary and not the raw file. The paper ablates none of D1–D2. D5 is not in the source: judgment call. Shelved: ~/os/knowledge/library/big-two-ai/zha-2021-douzero-deep-monte-carlo.md.
- **Revisit if:** the stage 3 throughput probe shows the net is the bottleneck (reopens D3), or a stage 5 size arm beats the control on a paired dev eval.

## 2026-11-12 — M3 loss: MSE on Monte-Carlo returns is the control; classification head is a stage 5 arm
- **Decision:** The control loss is the mean squared error between the taken action's Q and the hand's real return (stage plan, Mode 2 spec eq. 5). The loss-form arm in stage 5 is a 3-class head (1st / 2nd / neither) trained with cross-entropy, with Q = 2·P(1st) + P(2nd). The arm is tried with one-hot labels and with smoothed labels.
- **Alternatives:** Huber, L1, distributional (C51-style), ranking and custom losses. Dropped: none has a stated reason to fit this problem better than the two kept.
- **Rationale:** MSE is what the reference design uses, so stage 4 tests "does DMC learn here" and not a new loss. Classification has evidence under noisy targets, and a hand's return is noisy (the deal, three opponents). The smoothed-label variant is in the arm because the source's unsmoothed variant did not beat MSE.
- **Reference:** Zha et al. 2021, ICML (peer-reviewed), §4.2: "The learner maintains three global Q-networks for the three positions and updates the networks with MSE loss to approximate the target values based on the data provided by the actor processes." Farebrother et al. 2024, ICML (peer-reviewed), §5.2.1: "Overall, the benefits of cross-entropy losses can be partly attributed to less overfitting to noisy targets, an issue inherent to RL environments with stochastic dynamics or rewards." Its Fig. 4: HL-Gauss (smoothed) beats MSE; Two-Hot (unsmoothed) does not in online Atari. Limit: every RL test there uses bootstrapped TD targets, none uses Monte-Carlo returns or a card game; the 3-class placement head is this project's extension. Shelved: ~/os/knowledge/library/big-two-ai/zha-2021-douzero-deep-monte-carlo.md, farebrother-2024-stop-regressing-classification.md.
- **Revisit if:** the stage 4 loss is unstable or flat (the arm moves ahead of the other stage 5 arms), or the arm beats the control on a paired dev eval.

## 2026-11-12 — M3 reward: terminal 2/1/0/0 is the control; reward form stays a stage 5 arm
- **Decision:** The control reward is terminal 2/1/0/0 by placement, γ = 1, no mid-hand reward. The reward-form arm stays in stage 5 unconditionally, as plan §6 requires ("M3 explores reward form … before M4 freezes it"). No plan change.
- **Alternatives:** Arm candidates, not chosen here: centered placement, terminal margin (cards left), a blend of placement and margin, win-only. Each is sourced when stage 5 is planned. Mid-hand shaping on cards left stays rejected (plan §6).
- **Rationale:** 2/1/0/0 is the frozen evaluation metric (points per hand), so the control trains on what it is scored on. Plan §6 calls it the weakest hypothesis, so the arm is kept.
- **Reference:** Architecture plan §6 (starting hypothesis, untested in v2). None external — judgment call.
- **Revisit if:** the stage 5 reward-form arm beats the control on a paired dev eval, scored in points per hand.

## 2026-11-12 — M3 loop control: DouZero's code defaults; Adam is the stage 5 optimizer arm
- **Decision:** The control training loop copies DouZero's code defaults: RMSprop (lr 1e-4, alpha 0.99, eps 1e-5, momentum 0); ε = 0.01; gradient clipped at norm 40; 3,200 samples per update, each used once; the actor net sits in shared memory and gets the learner's weights after every update (stage plan, Mode 2 spec eq. 6–12). The stage 5 optimizer arm is Adam, starting from lr 3e-4.
- **Alternatives:** Adam (lr 3e-4) as the control. Rejected as control, kept as the arm: its source covers on-policy continuous control, not DMC. A smaller batch so the laptop loop updates more often. Rejected: off-reference, one more thing to explain if stage 4 is flat. AdamW: not decided here. Nate intends it for the transformer generalist arm; it is sourced when that arm is planned.
- **Rationale:** The control copies the reference so that stage 4 tests "does DMC learn here" and not a new optimizer or batch size, the same rule as the control net (2026-11-09).
- **Reference:** DouZero code (`douzero/dmc/arguments.py`, `dmc.py`, `utils.py`, `models.py`), read 2026-11-12 through fetch summaries that quoted the lines, not the raw files: `--learning_rate 0.0001`, `--alpha 0.99` ("RMSProp smoothing constant"), `--momentum 0`, `--epsilon 1e-5`, `--exp_epsilon 0.01`, `--max_grad_norm 40.`, `--batch_size 32`, `--unroll_length 100`; `actor_model.get_model(position).load_state_dict(model.state_dict())` after `optimizer.step()`. The optimizer's construction (`create_optimizers`) was not seen: RMSprop is inferred from the argument help text. Andrychowicz et al. 2021, ICLR (peer-reviewed), §3.7: "Use Adam optimizer with momentum β1 = 0.9 and a tuned learning rate (0.0003 is a safe default)". Limit: on-policy continuous control only. Shelved: ~/os/knowledge/library/big-two-ai/zha-2021-douzero-deep-monte-carlo.md, andrychowicz-2021-what-matters-on-policy-rl.md.
- **Revisit if:** the stage 4 loss is unstable or flat (the Adam arm moves ahead of the other stage 5 arms), the Adam arm beats the control on a paired dev eval, or the stage 3 probe shows the learner is the bottleneck (reopens samples per update).

## 2026-11-12 — M3 forced turns: stored as training samples; dropping them is a stage 5 arm
- **Decision:** On a forced turn (one legal action) the actor does not call the net, and the decision is still stored as a training sample with the hand's return. "Drop forced samples" is a stage 5 arm: identical training except one filter.
- **Alternatives:** Drop them in the control, so every update is 3,200 real choices. Rejected as control: off-reference. Store them with no arm. Rejected: the question is cheap to test and has no source.
- **Rationale:** DouZero stores every step, and the control copies the reference. No one reads a forced position's Q: storing them can only help through shared weights (about 30% more position → final score pairs in 4p1d), and can as easily dilute the gradient. Which one holds is not known.
- **Reference:** DouZero code (`douzero/dmc/utils.py`, `act`), read 2026-11-12 through a fetch summary: the loop appends an observation, calls the model and stores the action on every step, with no check on the number of legal actions. DouZero does not argue for it or ablate it. The benefit is unsourced — judgment call. Forced share 0.30–0.32 in 4p1d: "Finding: M2 forced moves, choice-only pass rate, and the move-window tail" (2026-11-07).
- **Revisit if:** the stage 5 arm beats the control on a paired dev eval, or the stage 3 probe shows the learner is the bottleneck.

## 2026-11-12 — M3 loop plumbing: spawned actors, a 64-hand queue, a 60 s timeout
- **Decision:** `train` starts actors with `torch.multiprocessing`'s "spawn" context, as daemon processes with one torch thread each. Actors put finished hands on a bounded queue of 64 hands (`QUEUE_MAX_HANDS`). The learner stops with an error if no hand arrives for 60 s (`QUEUE_TIMEOUT_SECONDS`). Hand `i` of actor `a` deals from the stream `train:{seed}:{a}:{i}`.
- **Alternatives:** "fork" start. Rejected: it copies the process while torch's threads may hold locks, and the copy can wait on them forever. An unbounded queue. Rejected: actors could run far ahead of the learner and train it on stale-policy samples. No timeout. Rejected: a dead actor would hang the run silently.
- **Rationale:** 64 hands is about 1.4 updates of samples at about 68 samples a hand, close to DouZero's 50 buffers of 100 steps (1.5 updates). A full queue blocks the actors, so samples are at most about one update old. The `train:` prefix keeps training streams apart from every evaluation stream; a test checks it.
- **Reference:** DouZero code (`douzero/dmc/arguments.py`: `--num_buffers 50`, `--unroll_length 100`, `--batch_size 32`), read 2026-11-12 through a fetch summary. Shelved: ~/os/knowledge/library/big-two-ai/zha-2021-douzero-deep-monte-carlo.md. Spawn, daemon and the timeout are judgment calls (engineering).
- **Revisit if:** stage 4 logs show the learner waiting on the queue for a large share of each update, or actors blocked on a full queue.

## 2026-11-12 — Finding: M3 stage 3 throughput, laptop, net actors and learner
- **Decision:** Recorded on the laptop (Apple M2, 4 performance + 4 efficiency cores), 4p1d, untrained control net in every seat, ε 0.01, one torch thread per worker, all workers reading one shared copy of the weights, 10 s per row, seed 14, 3 repeats. Decisions per second at 1 / 4 / 8 processes: 2,329 · 2,289 · 2,278 / 4,374 · 4,268 · 3,818 / 4,476 · 4,405 · 2,912. Learner alone, 4 torch threads, one fixed 3,200-sample batch: 14,390 · 16,891 · 15,940 samples per second.
- **Alternatives:** None — measurement.
- **Rationale:** One net decision costs about 0.43 ms against 0.03 ms for greedy, so the net sets the actor rate. Four processes give 1.9× one process; the efficiency cores add almost nothing. The laptop learner is about 4× faster than its actors, so on the laptop the actors are the limit. The load before each row was 3.5–7.1 and the last 8-process repeat sagged: the laptop numbers are rough. The learner read about 20,500 in the earlier run of the same day; the cause of the gap was not checked.
- **Reference:** results/specialist_explore/4p1d_throughput_net_Nates-MacBook-Air-133_dev_s10_seed14.json, from scripts/throughput.py at `11dad47` plus the shared-weights change (uncommitted at run time; the JSON flags it).
- **Revisit if:** a laptop training run is planned for more than a smoke test.

## 2026-11-12 — Finding: M3 stage 3 throughput, teapot, net actors and learner (answers Q1)
- **Decision:** Recorded on teapot (AMD EPYC 7443P, 24 cores × 2 threads, usable_cpus 48), same settings as the laptop finding. Decisions per second at 1 / 8 / 24 / 38 processes: 1,426 · 1,424 · 1,414 / 10,125 · 9,807 · 10,701 / 23,263 · 23,587 · 21,297 / 25,000 · 26,512 · 27,699. Learner alone, CPU, 24 torch threads: 14,182 · 19,641 · 19,514 samples per second.
- **Alternatives:** None — measurement.
- **Rationale:** Q1 (hyperthreads): 38 processes give a median 26,512 against 23,263 at 24, about 14% more. The gain is real and small. At 24 processes each worker runs at 68% of a lone worker, close to greedy's 65% on all cores, so the loss is not specific to the net. One decision is one sample, so the two sides compare directly: actors 23,000–27,000 and the learner about 19,500 are roughly balanced when measured apart. In training they share the same 24 cores and the learner rewrites the shared weights after every update; the combined rate is not measured. The first learner repeat is low in both teapot runs (14,182; 14,340); the cause was not checked.
- **Reference:** results/specialist_explore/4p1d_throughput_net_teapot_dev_s10_seed14.json, from scripts/throughput.py at `11dad47` plus the shared-weights change (copied to teapot for the run, uncommitted; the JSON flags it). Greedy on all cores: 23,130 per process at 24 against 35,747 alone, read from the terminal on 2026-11-12, not on file.
- **Revisit if:** the stage 4 budget probe (actors and learner together) gives well under 19,000 samples per second, or teapot's load is high at launch.

## 2026-11-12 — Finding: private weight copies halved the probe's net actor rate on teapot
- **Decision:** The first stage 3 probe gave each worker its own copy of the net (9 MB). On teapot it read 10,879 · 9,014 · 11,307 decisions per second at 24 processes and 9,256 · 9,040 · 8,872 at 38. With one shared copy the same rows read 23,263 · 23,587 · 21,297 and 25,000 · 26,512 · 27,699. The cause is cache contention: teapot's cores share a 32 MB L3 cache in groups of 6, and six private copies do not fit beside each other. `scripts/throughput.py` now shares one copy and checks it; the private-copy files are kept as `…_throughput_net-private-weights_…`.
- **Alternatives:** Causes ruled out first: one worker using several cores (`top`: 24 workers at 99.7% CPU, one thread each); cgroup throttling of the account (0 throttle events).
- **Rationale:** Six workers pinned to one cache group ran at 736 decisions per second each with private copies (52% of a lone worker) and at 1,366–1,371 with a shared copy (97%). The same two modes, alternated, at 24 unpinned workers: 466–478 against 953–993 each. `stacker.dmc.train` already shares the actor net, so training code was not affected; only the measuring tool was. The laptop shows the same effect (4 processes: about 2,400 private, about 4,300 shared).
- **Reference:** results/specialist_explore/4p1d_throughput_net-private-weights_{teapot,Nates-MacBook-Air-133}_dev_s10_seed14.json (commit `11dad47`, clean) against the shared-copy files of the two findings above. The pinned and alternated tests are in scratch/2026-11-12_teapot_placement_test.txt and scratch/2026-11-12_teapot_shared_weights_raw.txt, from scratch/shared_weights_probe.py: scratch, not tracked. DouZero shares its actor models the same way (`share_memory()` in `douzero/dmc/dmc.py`; shelved note zha-2021-douzero-deep-monte-carlo.md).
- **Revisit if:** a later design gives each actor its own net (for example per-actor exploration weights), or the pinned test is needed as tracked evidence (promote the scratch script and rerun).

## 2026-11-12 — Correction: teapot's 39 CPUs is a quota shared by all users, not an account limit
- **Decision:** Corrects "Finding: M2 teapot throughput, greedy" and "Correction: M2 teapot context was read from the terminal" (both 2026-11-07). They say the account may use 39 CPUs. `nproc` reports 39 because the cgroup slice that holds all users has `cpu.max` = 38.75 CPUs. The account's own slice allows 40 CPUs and a process may run on all 48 logical CPUs (`sched_getaffinity`, the JSONs' `usable_cpus` 48). The measured rates stand.
- **Alternatives:** None — correction.
- **Rationale:** The limit is shared: other users' work lowers what this account gets, and 38 processes is not a hard cap for one account on an idle box. The comment in scripts/throughput.py ("teapot: 39 of 48") repeats the old reading and is to be fixed with the next change to that file.
- **Reference:** Read on teapot 2026-11-12 from `/sys/fs/cgroup` (`cpu.max`, `cpu.stat`: 0 throttle events on the user slice), `nproc` and `lscpu`; terminal reads, not on file.
- **Revisit if:** a run is throttled (`cpu.stat` shows throttle events on the user slice).

## 2026-11-17 — An actor-throughput stage is added to `specialist_explore`, after stage 4 and before the arms stage
- **Decision:** A new stage makes the actors supply samples faster without changing what the net learns. It runs after stage 4 (learning signal) and before the arms stage (stage 5 in the stage plan; its number and every reference to it stay as they are). First piece: a ceiling probe on teapot. Stop rule: projected gain under 1.5× → a Finding and no build. Stage 4's runs stay on today's actor code, and its smoke-run curve is the baseline the fast actor must reproduce. Order if built: cheaper single calls; then batching inside each actor (one actor plays many hands and scores the decisions due together); the batch goes to the GPU only if the CPU batch falls short of the learner's rate.
- **Alternatives:** Build before stage 4's runs (the first real curve would come from new code, with no baseline to check it against). Not build (run rate stays at the actors' rate). A GPU inference server with today's one-hand actors (at most one decision per actor in a batch, and a round trip between processes per decision).
- **Rationale:** The stage 4 budget probe (teapot, `7a4a9d5`, 750 updates, GPU learner): 24 / 32 / 38 actors gave 24,846 / 24,026 / 23,610 samples per second, and the learner waited about 73 s and computed about 30 s in each. So the actors set the rate, more actors add nothing, and the learner could take about 80,000 samples per second, 3.2× today's. Stage 3 measured the net at about 25× the engine's share of an actor's time, so the net call is where the time is. The gain of each design is not measured; the probe measures it before any design is chosen. Later milestones multiply every run by seeds and configs.
- **Reference:** runs/specialist_explore/probe_a{24,32,38}_u750_seed20/log.jsonl (gitignored, on laptop and teapot); "Finding: M3 stage 3 throughput, teapot, net actors and learner" (2026-11-12). No outside source read yet for the design: the library step (DouZero's actor placement, SEED RL) is owed at the design choice. unverified until then.
- **Revisit if:** the ceiling probe projects under 1.5×; or stage 4's 60M curve is flat long before the end, so more samples per hour buy nothing in this milestone.

## 2026-11-17 — Finding: M3 stage 4 budget probe, teapot, actors and GPU learner together
- **Decision:** Recorded on teapot at `7a4a9d5`: 750 updates (2.4M samples), seed 20, learner on one RTX 4090, 4 learner threads. 24 / 32 / 38 actors gave 24,846 / 24,026 / 23,610 samples per second. In each the learner waited about 73 s for samples and computed about 30 s. Stage 4's runs use 24 actors. Eval probe (checkpoints 0 and 750, 100 dev deals, seed 22): 4.6–6.5 s per (checkpoint, field), about 0.065 s per deal.
- **Alternatives:** None — measurement.
- **Rationale:** The actors set the rate and more actors add nothing, so 24 is the smallest count that gives all of it. The learner is idle about 70% of the time: it could take about 80,000 samples per second, 3.2× the measured rate. This is the basis of the actor-throughput stage (entry of 2026-11-17).
- **Reference:** runs/specialist_explore/probe_a{24,32,38}_u750_seed20/log.jsonl (gitignored, laptop and teapot); results/specialist_explore/probe_a24_u750_seed20_eval_dev_n100_seed22_ckpt0-750.* (commit `c571215`).
- **Revisit if:** the actor code changes (the fast-actor stage), or teapot is loaded at launch.

## 2026-11-17 — Finding: M3 stage 4 label-shuffle control passes
- **Decision:** Two 10M-sample runs on teapot at `7a4a9d5`, seed 20, 24 actors, identical except that the control permutes the returns inside each batch. Scored on 1,000 dev deals (seed 22), all 4 rotations, against random. Real run: +1.003 [+0.987, +1.020] at 10M, flat from 2M; loss 0.330 at the last update against a return variance of 0.626. Shuffled run: −0.494 at 10M; loss 0.641 against a return variance of 0.641. Untrained net: −0.141. Verdict: pass.
- **Alternatives:** None — measurement.
- **Rationale:** With the pairing of returns to decisions broken, the loss stays at the variance of the returns and the net does not beat random; with the pairing intact the loss falls to about half and the net beats random by a point per deal. So the real run's edge comes from the labels, not from a leak in the pipeline or the eval. Oddity, cause untested: the shuffled net is worse than the untrained net (−0.494 against −0.141). It passes on 61% of its turns and its Q values are nearly flat across actions. Seen in a scratch check, not a tracked script.
- **Reference:** results/specialist_explore/4p1d_dmc_teapot_a24_u3125_seed20_eval_dev_n1000_seed22.{csv,json,png} and results/specialist_explore/4p1d_dmc_teapot_a24_u3125_seed20_shuffled_eval_dev_n1000_seed22_ckpt0-3125.{csv,json} (commit `c571215`; the PNG is not committed yet). Losses from runs/specialist_explore/<run>/log.jsonl (gitignored). Exploration: dev deals, one seed, not evidence.
- **Revisit if:** the pipeline changes in a major way (the scheduled label-shuffle rerun), or the pass lean of the shuffled net is needed as evidence (promote the scratch check to a tracked script first).

## 2026-11-17 — Finding: M3 stage 4, the control net learns on 4p1d over 60M samples (no Tier-1 stop)
- **Decision:** One 60M-sample run on teapot at `7a4a9d5`, seed 20, 24 actors, a checkpoint every 1,250 updates (4M samples). Every checkpoint scored on the same 1,000 dev deals (seed 22), all 4 rotations, ε = 0. Against random: −0.141 untrained, +0.996 at 4M, +1.077 [+1.062, +1.091] at 60M. Against greedy: −0.517 untrained, +0.551 at 4M, +0.633 at 20M, +0.719 at 40M, +0.809 [+0.789, +0.829] at 60M. Loss at the last update 0.322 against a return variance of 0.621. The flat rule (interval against random includes 0 at every checkpoint) is not met: the interval is clear of 0 at every trained checkpoint.
- **Alternatives:** None — measurement.
- **Rationale:** The control beats both fields, so the milestone goes on. Against random the gain is nearly all in by 4M. Against greedy the curve is still rising at 60M (+0.09 over the last 12M samples), so the net has not plateaued: arms compared at 60M measure how fast a variant learns, not how strong it ends. The standard deviation of the per-deal differences is 0.23–0.36 per point, so 1,000 deals detect an edge of 0.020–0.032 (2.8 σ / √N); every gap above is far larger. One seed: the size of run-to-run noise is not measured.
- **Reference:** results/specialist_explore/4p1d_dmc_teapot_a24_u18750_seed20_eval_dev_n1000_seed22.{csv,json,png} and `_deals.csv` (not committed yet), from scripts/evaluate_checkpoints.py and scripts/plot_checkpoint_curve.py (the plot script is not committed yet). Run log: runs/specialist_explore/4p1d_dmc_teapot_a24_u18750_seed20/log.jsonl (gitignored). Exploration: dev deals, one seed, not evidence; multi-actor runs are not repeatable bit for bit.
- **Revisit if:** a repeat of the control (the noise-floor run) differs from this curve by more than the gaps between arms; or the arm run length is set (the curve against greedy has not flattened by 60M).

## 2026-11-22 — Arms: run order of the `specialist_explore` exploration-arms stage
- **Decision:** Order: actor-throughput ceiling probe → one 300M control run → two control repeats at arm length → width × learning-rate grid → re-base once if the grid has a winner → depth → history window → actor random rate 0 → heuristic chair → classifier head → Adam → one combined run. Conditional runs (rate 1e-3, LSTM 256, GTrXL, deeper nets, sample reuse, random rate 0.05, near-best exploration) run only on their triggers.
- **Alternatives:** Cheapest arm first; one factor at a time with no grid; a broad sweep over all knobs (ruled out by the brief: one hypothesis per arm).
- **Rationale:** The control band comes first because no arm can be read without it. Width and rate go next because every later arm runs on the net and rate they pick. Depth and history follow because they change the net's shape. Loss, exploration and opponent arms are cheaper to read on a settled base. Adam is late because it is compared against the grid's RMSprop runs. The ordering itself is an unsourced judgment call.
- **Reference:** Stage plan `docs/stage-plans/specialist_explore.md`, "Stage 5 — exploration arms". Godbole 2023, README on nuisance hyperparameters: "optimizer hyperparameters must be tuned separately to make fair comparisons between different settings of the scientific hyperparameters."
- **Revisit if:** the 300M curve shows the control is already flat (then capacity arms matter less and exploration arms move up), or the budget probes show the grid alone uses over half the cap.

## 2026-11-22 — Arms: width and learning rate are tested as one grid
- **Decision:** Width {256, 512, 1024} × RMSprop learning rate {1e-4, 3e-4}, equal samples, wall-clock reported; five new runs beside the control cell (512, 1e-4). Hypotheses: 1024 = 512 features are too few; 256 = 512 is more than needed (a tie means cheaper actors); 3e-4 = the net is short of movement per update.
- **Alternatives:** Width alone at 1e-4 (confounds width with a rate tuned for 512); a full rate sweep per width (three or more rates × three widths, too many runs); width 2048 (actor cost, no hypothesis beyond 1024's).
- **Rationale:** The best rate can shift with width, so a width run at one rate cannot separate "too small" from "wrong rate". Two rates per width is the smallest design that can. Width is tested before depth because wider is the lower-risk direction in the sources below. Transfer limit: those sources use bootstrapped TD targets with an actor (Ota) or on-policy value nets (Andrychowicz); DMC regresses on Monte-Carlo returns. Predicting the result for this net is the project's own judgment. DouZero reports no ablation of net size.
- **Reference:** Godbole 2023 (quote in the entry above). Ota 2021 §4.1 (unreviewed preprint): "we can observe consistent improvement when making the network wider". Andrychowicz 2021 §3.2: "for the value function there seems to be no downside in using wider networks". Stage 4 gradient norms: p50 0.534, p99 1.207, max 4.25.
- **Revisit if:** both rates lose at a width through instability (add a lower rate for that width), or 1024 wins by a wide margin (2048 becomes a question for Nate).

## 2026-11-22 — Arms: learning rate 1e-3 runs only if 3e-4 beats 1e-4 at width 512
- **Decision:** One run at 1e-3 on the 512 net, only when 3e-4 is a candidate or winner against 1e-4 at 512.
- **Alternatives:** Always run 1e-3 (a run with no hypothesis if 3e-4 already loses); a rate below 1e-4 (the curve is still rising and steps are small, so nothing points down).
- **Rationale:** If a 3× larger step helps, the useful range is not bounded yet and one more point bounds it. If it does not help, a 10× step has no reason to. Unsourced, judgment call: no source tests RMSprop rates for DMC.
- **Reference:** Andrychowicz 2021 §3.7: "the learning rate influences the performance very strongly" (on-policy, Adam; licenses testing the rate, not a value).
- **Revisit if:** 1e-3 also wins (the range is still open; ask Nate before a fourth value).

## 2026-11-22 — Arms: depth is tested at 3 layers; deeper only if 3 loses
- **Decision:** One run with 3 hidden layers at the base width and rate, against 5. Hypothesis: scoring a play is a chain of about 4 steps, so 3 layers fall behind against the heuristic and greedy more than against random. Deeper nets (8 plain layers, then a residual form) are built only if 3 loses. If 3 matches 5, the late-fusion state trunk is reopened with Nate.
- **Alternatives:** Test 8 layers first (higher cost per sample and the riskier direction); a depth × rate grid (assumption approved with the summary: depth runs at the base rate only); skip depth.
- **Rationale:** Removing layers is cheap and answers "is the depth used". The "4 steps" figure is unsourced, a judgment call. Deeper is the direction with reported failures, but the mechanism named for them does not exist in DMC, so depth is not ruled out, only ordered second. The one DouZero depth result has no seeds or intervals.
- **Reference:** Ota 2021 §4.1: "we observe that the performance becomes worse as the network becomes deeper" (SAC/TD3, TD targets). Bjorck 2021, abstract only: "instability from taking gradients through the critic is the culprit". Chen 2023 (DouRN) §IV-A: "the effect of simple replacement is not satisfactory"; "the training cost also increased considerably".
- **Revisit if:** 3 layers lose (run 8 plain), or the depth result flips at the other grid rate.

## 2026-11-22 — Arms: history window is tested at 0 and 96; 190 moves to the generalist milestone
- **Decision:** Two runs, window 0 and window 96, against 15. Window 0 asks whether recent move order matters at all; 96 asks whether earlier rounds matter. Window 190 is not run in this stage. Amends "M3 history window starts at 15 moves; 190 is an exploration arm" (2026-11-08).
- **Alternatives:** 190 as logged (sized for larger tables; the longest 4p1d hand seen is 83 moves, so 96 already covers a whole hand); 30 or 45 (no hypothesis separate from 96).
- **Rationale:** 96 is the smallest window that holds every 4p1d hand seen, so "whole hand" is tested without padding cost for games this stage does not play. The played cards are already exact in the state grids, so the window only adds order and passes; a tie is a likely outcome. Known gap: a tie at 96 cannot separate "the information is useless" from "the LSTM failed to extract it" (hand-saved pass-memory features are not built in this stage).
- **Reference:** Zha 2021 App. C.1: "we consider the most recent 15 moves" (a default, never ablated there). Ni 2023 §5.1: "LSTM-based agents start to falter at a memory length of 250", so 96 is inside the LSTM's working range. Hand length 83: baselines-milestone data.
- **Revisit if:** the generalist milestone starts (190 returns for longer games), or 96 ties and the pass-memory gap needs closing.

## 2026-11-22 — Arms: LSTM summary stays 128; 256 runs only if window 96 wins
- **Decision:** History summary size fixed at 128. One run at 256 with window 96, only if window 96 is a candidate or winner against 15.
- **Alternatives:** 256 at window 15 (15 moves into 128 numbers has no stated shortage); 256 unconditionally at 96 (cannot be read if 96 itself does not help).
- **Rationale:** A larger summary only has a hypothesis once a longer history is shown to carry something. Unsourced, judgment call.
- **Reference:** None beyond the entry above.
- **Revisit if:** window 96 wins.

## 2026-11-22 — Arms: the GTrXL history encoder is conditional on window 96 and summary 256 both winning
- **Decision:** A GTrXL encoder at window 96 is built and run only if window 96 beats 15 and summary 256 beats 128 at window 96. Otherwise it moves to the generalist milestone. Amends "Transformer is an M3 stage 5 history-encoder arm, not an alternative to DMC" (2026-11-08), which had it as an arm without a condition.
- **Alternatives:** Run it unconditionally (a new module and a training risk with no sign the history is the limit); drop it for good.
- **Rationale:** Attention is reported to pay off on long memory and to cost samples on short memory. A 4p1d hand is short and its card memory is exact in the state. Two wins in a row (longer window, larger summary) are the sign that history capacity is the limit. "Variety of histories favors attention" is unsourced, a judgment call.
- **Reference:** Ni 2023 §5.3: "Transformer-based agents show worse sample efficiency than LSTM-based agents". Parisotto 2020 §3: "the canonical transformer is significantly difficult to optimize"; Fig. 2: "The GTrXL has a substantial gain over LSTM in memory-based environments".
- **Revisit if:** both conditions hold, or the generalist milestone opens.

## 2026-11-22 — Arms: actor random rate 0 runs now; 0.05 and near-best exploration only on a plateau
- **Decision:** One run at ε = 0 against the control's 0.01. Hypothesis: the deal gives enough variety and random moves only add noise to the returns. ε = 0.05, and near-best exploration (the actor sometimes plays its 2nd or 3rd ranked move, plus a little random) continued from the plateaued checkpoint against the control continued the same length, run only if the control plateaus against the heuristic. Nate reads the plateau from the 300M curve; no numeric rule is set. This is the first log entry for the conditional ε arm noted in the stage plan on 2026-11-13.
- **Alternatives:** All three rates now (0.05 has no hypothesis while the curve rises); Boltzmann exploration; no exploration arm.
- **Rationale:** ε = 0 is the cheapest arm and its hypothesis is live now. More exploration is a remedy for a stall, so it waits for one. All of this is unsourced, a judgment call: DouZero uses 0.01 without an ablation, and a web pass on 2026-11-22 found no source testing near-best or Boltzmann exploration against ε-greedy in DMC card games.
- **Reference:** Zha 2021 (ε = 0.01 default, no ablation).
- **Revisit if:** the control plateaus against the heuristic, or ε = 0 loses clearly (then 0.05 gains a hypothesis).

## 2026-11-22 — Arms: one heuristic chair in a random seat, every hand
- **Decision:** One run where, in every self-play hand, one randomly chosen seat is played by the heuristic agent and the other three by the learner's net. Hypothesis: meeting a different style improves play against it without losing to self-play nets. Judged on greedy and on net against net versus the control; its score against the heuristic is reported but flagged as contaminated. Whether the chair's own decisions are stored as samples is settled when the piece is planned.
- **Alternatives:** Conditional on a self-play weakness showing first (Nate chose unconditional); a mix of past checkpoints as opponents (a league, too large for this stage); greedy in the chair.
- **Rationale:** Pure self-play only meets its own style. The heuristic passes and holds cards in ways the net may never produce. Whether that transfers is unsourced, a judgment call. Training against the yardstick makes that yardstick unusable for this arm, so two other measures judge it.
- **Reference:** Patwa 2026 §3 (a hand-aware rule-based baseline as a distinct style; precedent for the heuristic, not for this arm).
- **Revisit if:** the arm wins against the heuristic but loses net against net (overfit to one opponent).

## 2026-11-22 — Arms: the loss arm is one classifier-head run; Gaussian NLL is not run
- **Decision:** One run with a three-class head (1st / 2nd / neither), cross-entropy loss, Q = 2·P(1st) + P(2nd). A tie keeps MSE. Label form (one-hot or smoothed) is settled when the piece is planned. A Gaussian mean-and-variance head is not run. Amends "M3 loss: MSE on Monte-Carlo returns is the control; classification head is a stage 5 arm" (2026-11-12), which had one-hot and smoothed as two runs.
- **Alternatives:** Two runs, one-hot and smoothed; Gaussian NLL (analysed at Nate's request); β-NLL; a distributional head over more bins.
- **Rationale:** The return takes three values, so three classes fit it exactly and the Q value follows from the class probabilities. A Gaussian is the wrong shape for a 0/1/2 outcome (the project's own judgment) and carries a known mean-fit failure. Transfer limit: Farebrother tests TD-style value learning; applying it to Monte-Carlo returns is the project's extension, and the source does not license expecting a gain.
- **Reference:** Farebrother 2024 §5.2.1: "the benefits of cross-entropy losses can be partly attributed to less overfitting to noisy targets". Seitzer 2022 §1: Gaussian NLL "can additionally lead to subpar mean fits".
- **Revisit if:** a continuous reward is adopted (the Gaussian objection weakens), or the classifier head wins (then the label form becomes a second run).

## 2026-11-22 — Arms: Adam is tested at 1e-4 and 3e-4 on the original 512 net
- **Decision:** Two Adam runs, 1e-4 and 3e-4, on the control net (512, 5 layers), compared with the grid's RMSprop runs at the same two rates. Amends "M3 loop control: DouZero's code defaults; Adam is the stage 5 optimizer arm" (2026-11-12), which started Adam from 3e-4 only.
- **Alternatives:** Adam at 3e-4 only (a tuned-default arm against a one-rate control is not a fair comparison); Adam on the re-based net (breaks the match with the grid's RMSprop cells); AdamW (no weight decay in this stage).
- **Rationale:** Each optimizer gets the same two rates, so the comparison is optimizer against optimizer at matched tuning. Approved with the summary as a stated assumption.
- **Reference:** Sivaprasad 2020, abstract: "a fair assessment of optimizers' performance must take the computational cost of hyperparameter tuning into account". Andrychowicz 2021 §3.7: "0.0003 is a safe default" for Adam (on-policy).
- **Revisit if:** Adam wins at one rate only (a third rate each side), or the grid's winner is not at width 512 (ask Nate whether Adam repeats there).

## 2026-11-22 — Arms: batch 3,200, clip 40, constant rate and no weight decay stay fixed
- **Decision:** No arm for batch size, gradient clip, a rate schedule or AdamW.
- **Alternatives:** A batch arm (1,600 / 6,400); a lower clip; cosine or linear decay; AdamW.
- **Rationale:** Batch 3,200 is DouZero's default (32 × 100), never tuned there; Nate: keep it unless steps turn extremely noisy, and they are calm. The clip never fired in 18,750 updates, so changing 40 changes nothing unless it is cut by 10× with no hypothesis. The curve is still rising, so there is nothing to anneal. Samples are used once, so weight decay has no overfitting to counter. The last two are unsourced, judgment calls, approved with the summary as stated assumptions.
- **Reference:** Stage 4 run (2026-11-17 finding): gradient norm p50 0.534, p99 1.207, max 4.25, 0 of 18,750 updates clipped. Zha 2021 (batch 32 × unroll 100, no ablation).
- **Revisit if:** gradient norms become extremely noisy at 3e-4 or in a wider net; the clip starts firing; a run plateaus with a noisy loss (a schedule gains a hypothesis); sample reuse is built (weight decay gains one).

## 2026-11-22 — Arms: the reward-form arm is dropped from this stage and moves to the generalist milestone
- **Decision:** Reward stays terminal 2/1/0/0 for every run in this stage. No reward-form arm. Amends "M3 reward: terminal 2/1/0/0 is the control; reward form stays a stage 5 arm" (2026-11-12) and departs from plan §6; Nate amends the plan.
- **Alternatives:** Run the arm as logged (cards-left or margin rewards); run it only if the curve stalls.
- **Rationale:** A reward change alters what "better" means, so it cannot be scored on the same yardstick without a second argument about which reward is the goal. At 4p1d only two seats score 0, so the signal is not sparse enough to need shaping. Unsourced, judgment call.
- **Reference:** Plan §6; the 2026-11-12 reward entry.
- **Revisit if:** larger tables leave more seats on 0, or a curve stalls against the heuristic with exploration arms exhausted.

## 2026-11-22 — Arms: forced turns stay stored; the drop arm is removed
- **Decision:** Forced turns remain training samples. No arm. Amends "M3 forced turns: stored as training samples; dropping them is a stage 5 arm" (2026-11-12).
- **Alternatives:** Run the drop arm as logged.
- **Rationale:** The actor already skips the net on forced turns, so storing them costs no actor time. Hands, not learner updates, are the scarce resource (the learner could take about 3.2× more samples than the actors make), so dropping samples saves nothing that is short. Unsourced, judgment call.
- **Reference:** `src/stacker/dmc.py` (forced-turn branch in `self_play_hand`); 2026-11-17 budget-probe finding (about 25,000 samples/s made, about 80,000/s learnable).
- **Revisit if:** a fast actor makes the learner the bottleneck.

## 2026-11-22 — Arms: sample reuse is built only if 3e-4 beats 1e-4
- **Decision:** A pool of about 1M recent samples, each seen about twice, is designed and run only if 3e-4 is a candidate or winner in the grid. Before its design, the body of Fedus 2020 is read and its shelf note updated.
- **Alternatives:** Build it now (new pipeline code with no sign the net is short of updates); never.
- **Rationale:** A larger step winning says the net wants more movement per sample; reuse is the other way to give it that. If the larger step does not win, reuse has no hypothesis. The link between the two is unsourced, a judgment call. The pool size and reuse count are placeholders, not copied from a paper.
- **Reference:** Fedus 2020, abstract only: "the ratio of learning updates to experience collected (replay ratio)" as a property to vary. D'Oro 2023, abstract: raising the ratio is "an appealing strategy" that needs resets to scale. Both use off-policy TD methods.
- **Revisit if:** the trigger fires.

## 2026-11-22 — Arms: exact layer-1 caching goes to the actor-throughput stage; the late-fusion trunk is deferred
- **Decision:** Caching the state's share of the first MLP layer across a decision's moves (same net, same scores) is a candidate for the actor-throughput stage, not an arm. A late-fusion state trunk (a different net) is not built unless depth 3 matches depth 5. Follows the deferred alternative in "M3 control net: DouZero-shaped, LSTM 128 + 6×512 MLP, concatenated input" (2026-11-09).
- **Alternatives:** The trunk as an arm now; neither.
- **Rationale:** Caching changes speed only, so it belongs with the speed work and needs an equality test, not a training comparison. The trunk changes the net and only has a hypothesis if the depth is shown to be unused. Unsourced, judgment call.
- **Reference:** Explainer worked for Nate on 2026-11-22: MLP multiplications per decision 17.6M → 10.0M at 8 legal moves (arithmetic on the control's sizes, not a measurement).
- **Revisit if:** depth 3 ties depth 5, or the ceiling probe names the MLP as the actor's main cost.

## 2026-11-22 — Arms: no new activation, normalization, initialization or pass-memory features
- **Decision:** ReLU, no normalization layers, default initialization and the current state features stay fixed. tanh, layer norm and hand-saved pass-memory features are not run, not even conditionally. A run that turns unstable is recorded as a loss for that setting.
- **Alternatives:** tanh as an arm; layer norm as a rescue for unstable wide or deep runs; pass-memory features beside the window arms.
- **Rationale:** None has a hypothesis tied to something seen in this net: training is stable and steps are calm. The one source favouring tanh covers shallow on-policy nets and adds its own limit. A rescue layer would hide the result the arm exists to measure. Leaving out pass memory leaves the gap named in the history-window entry.
- **Reference:** Andrychowicz 2021 §3.2: "Use tanh both as the activation function (if the networks are not too deep)" (on-policy; does not predict a deep Q-net).
- **Revisit if:** two or more arms fail through instability, or window 96 ties and the pass-memory question needs an answer.

## 2026-11-22 — Arms: the arms start after the ceiling probe and do not wait for a fast-actor build
- **Decision:** The actor-throughput stage's ceiling probe runs first (about 15 minutes). Projected gain under 1.5×: no build, the arms start. Otherwise the 300M control, the control repeats and the grid run while the build proceeds, and that stage's same-curve check decides whether old-actor and new-actor runs may share a plot. Amends "An actor-throughput stage is added to `specialist_explore`, after stage 4 and before the arms stage" (2026-11-17).
- **Alternatives:** Finish the build first, as logged (idle teapot hours); skip the probe.
- **Rationale:** The probe is cheap and decides whether a build happens at all. The first runs are needed either way and do not depend on actor speed, only their wall-clock does.
- **Reference:** Stage plan, actor-throughput stage (stop rule under 1.5×; same-curve check).
- **Revisit if:** the same-curve check fails for the fast actor (then runs from the two actors are never compared, and the control band is rerun).

## 2026-11-22 — Arms: one 300M control run sets the arm length
- **Decision:** One control run of 300M samples, seed 20, first. Nate sets the arm length from its curve at the point where it has bent, capped at 180M; 120M if it never bends.
- **Alternatives:** Arms at 60M (stage 4's length; measures learning speed, not end strength); all arms at 300M (five times the budget); a numeric bend rule.
- **Rationale:** Stage 4's curve against greedy was still rising at 60M, so a 60M comparison cannot tell a faster learner from a stronger one. One long run is the cheapest way to see where gains slow. The cap and the fallback are budget choices, unsourced judgment calls.
- **Reference:** 2026-11-17 finding (still rising at 60M, +0.09 over the last 12M). 300M at today's speed is about 4.5 h, a placeholder until the 2-minute probe.
- **Revisit if:** the curve bends before 60M (shorter arms), or is still steep at 300M (ask Nate).

## 2026-11-22 — Arms: three control seeds, arms one seed, a second seed before "winner"
- **Decision:** The control has three training seeds: 20 (the 300M run, read at arm length), 21 and 23. Arms run seed 20. An arm that qualifies as a candidate gets a second seed (21) before it is called a winner. Seed 22 is skipped because it is the dev-deal seed. All seeds ≥ 20; test seeds 0–2 untouched.
- **Alternatives:** Three seeds for every arm (three times the budget); one control seed (no measure of run-to-run spread); same seed as the only control (multi-actor runs are not repeatable bit for bit, so a shared seed does not remove training luck).
- **Rationale:** Run-to-run spread in RL is large enough to mimic an improvement, and stage 4 measured none of it. Three control runs give a band; a second seed on candidates spends repeats only where they change a decision. Three seeds do not support a significance claim, which is acceptable because nothing here is a claim.
- **Reference:** Henderson 2018, abstract only: "it is difficult to determine whether improvements over the prior state-of-the-art are meaningful" without significance metrics. Agarwal 2021 §3: "Statistical concerns cannot be satisfactorily addressed with few runs." Eimer 2023, abstract: "the separation of tuning and testing seeds".
- **Revisit if:** the three control seeds spread wider than the gaps between arms (more control seeds before any arm is read).

## 2026-11-22 — Arms: the heuristic is the main yardstick; greedy is plotted beside it
- **Decision:** The score is the paired difference against the heuristic agent on 1,000 dev deals (seed 22), all rotations, ε = 0, averaged over the last 3 checkpoints. Greedy is scored and plotted beside it. Random is no longer scored. Stage 4's 60M checkpoints are also scored against the heuristic.
- **Alternatives:** Greedy as the main field (Nate: a bad strategy, not a fair yardstick); the final checkpoint alone (noisier); the best checkpoint (selects on noise).
- **Rationale:** A measure should come from the strongest fixed opponent available. Random saturated by 4M samples. Averaging three checkpoints damps checkpoint-to-checkpoint noise without choosing a favourable one. Open risk: whether the net beats the heuristic at all is not yet measured.
- **Reference:** 2026-11-17 finding (random +0.996 by 4M). `scripts/evaluate_checkpoints.py --fields heuristic` already exists.
- **Revisit if:** every run sits far below or far above the heuristic so arms cannot be told apart (then greedy or net against net becomes the main measure, Nate's call).

## 2026-11-22 — Arms: the rule by which a result counts
- **Decision:** Candidate = the 95% bootstrap interval over deals of [arm − mean of the three control seeds] is above 0, and the arm's end score is above every control seed. Winner = a candidate whose second seed passes the same test. Loses = the mirrored test against the worst control seed. Anything else is a tie and the control setting stays. The rule labels results; Nate chooses from the graphs. Exploration only: no label is a claim.
- **Alternatives:** The deals interval alone (ignores training luck); "above the control mean" alone; a test across seeds (not usable at 3 seeds).
- **Rationale:** The deals interval removes deal luck because every net plays the same deals. It says nothing about training luck, which a shared seed does not remove either. "Above all three control seeds" is a blunt guard for that, and the second seed is the repeat. A bootstrap or t-test across three seeds is not trustworthy, so none is used.
- **Reference:** Agarwal 2021 §4.1: "with 3 runs, bootstrap CIs underestimate the true 95% CIs". Colas 2018 §5.1: "the bootstrap confidence interval test should not be used with small sample sizes (< 10)". Per-deal SD 0.23–0.36, so 1,000 deals detect 0.020–0.032 (2026-11-17 finding).
- **Revisit if:** the rule labels nearly everything a tie (the band is too wide: more control seeds or longer runs), or nearly everything a candidate.

## 2026-11-22 — Arms: net against net for the heuristic-chair arm and for winners
- **Decision:** The arm's net in one seat against the control's net (seed 20, arm-length checkpoint) in the other three, same dev deals. Run for the heuristic-chair arm and for every winner. Needs a small eval option: a second checkpoint as the field.
- **Alternatives:** For every arm (eval time for runs that already read clearly); never.
- **Rationale:** Fixed opponents can miss a net that exploits them but loses to stronger play. A direct match is the check, and it is the only clean one for an arm trained against the yardstick. Unsourced, judgment call.
- **Reference:** `scripts/evaluate_checkpoints.py`, `paired_differences` in `scripts/evaluate_agents.py`.
- **Revisit if:** net against net disagrees with the heuristic score for a winner (then it runs for all arms).

## 2026-11-22 — Arms: re-base once after the grid if the grid has a winner
- **Decision:** If the grid has a winner, its width and rate become the base for the depth, history, ε, heuristic-chair, classifier and combined runs, with one more seed so the new base has three. If not, the original control stays. Adam stays on the original 512 net. No second re-base.
- **Alternatives:** Never re-base (later arms tested on a net we would not keep); re-base after every winner (each costs control seeds and breaks comparisons).
- **Rationale:** Width and rate change what every later arm sits on, so they are the one result worth carrying forward. One re-base bounds the cost. Unsourced, judgment call.
- **Reference:** None.
- **Revisit if:** a later winner is large enough that Nate wants it in the base.

## 2026-11-22 — Arms: one combined run; leave-one-out only if it disappoints
- **Decision:** After all single arms, one run with every winner together. If it loses to the best single winner, leave-one-out runs, one per winner.
- **Alternatives:** A full factorial of winners; leave-one-out always; no combined run.
- **Rationale:** Gains measured one at a time may not add. One run tests whether they hold together; the costly diagnosis is paid only when they do not. Unsourced, judgment call.
- **Reference:** None.
- **Revisit if:** there are more than four winners (leave-one-out may not fit the cap; ask Nate).

## 2026-11-22 — Arms: a 60-hour teapot cap; a run stops early only if its loss blows up
- **Decision:** The stage is capped at 60 teapot hours at today's speed, a placeholder until the 2-minute probes. Over the cap, conditional runs are cut first, then second seeds of the weakest candidates, Nate's call. A run is stopped early only when its loss blows up, recorded as a loss for that setting.
- **Alternatives:** No cap; early stopping on a weak curve (kills slow starters and biases toward fast learners).
- **Rationale:** Estimates: up to 28 runs, about 54 h at 120M and about 78 h at 180M, so the cap binds at the longer length and forces the cut order to be set in advance. Stopping only on blow-up keeps every curve full length for the graphs.
- **Reference:** Stage plan budget table; training 46 min per 60M samples (stage 4, real). Budget rule in the plan: every estimate is re-made from a 2-minute probe on the target box before launch.
- **Revisit if:** the probes move the total by more than 25%, or a fast actor is built.

## 2026-11-22 — Arms: what gets plotted
- **Decision:** Six plots from one rerunnable script: (1) score against the heuristic by samples, with the control band, arm curves and deal-interval bars, one panel per arm family; (2) the same against greedy; (3) the same against wall-clock hours; (4) training loss and gradient norm by update; (5) end score of every arm against the control band; (6) the 300M seed-20 curve over stage 4's 60M seed-20 curve.
- **Alternatives:** Tables only; one plot per run.
- **Rationale:** Nate chooses between arms from graphs. Samples and hours are both shown because a wider net can win per sample and lose per hour. Plot 6 is a free read on same-seed repeatability.
- **Reference:** Stage plan, "Plotted". Existing `scripts/plot_checkpoint_curve.py` as the starting point.
- **Revisit if:** Nate asks for another view.

## 2026-11-22 — Arms: Adam uses PyTorch's default β2 and eps
- **Decision:** The Adam runs (set 10) use β1 0.9, β2 0.999, eps 1e-8, no weight decay (`ADAM_BETAS`, `ADAM_EPS` in `dmc.py`; stage plan, spec part 17).
- **Alternatives:** eps 1e-5, matching the RMSprop control and common in RL code. Not taken: no shelved source.
- **Rationale:** The default is what "Adam" means to a reader. β2 and eps are an unsourced judgment call (Nate, 2026-11-22).
- **Reference:** Andrychowicz 2021 §3.7, for β1 0.9 only (on-policy continuous control).
- **Revisit if:** an Adam run's loss is unstable early, or Adam wins and is carried forward.

## 2026-11-23 — Finding: actor-throughput ceiling probe, teapot
- **Decision:** Recorded on teapot at `6d3ae10` (clean tree), dev seed 14, 60 s split: one actor spends 78% of its time choosing (forward 47.0 s of 60.0 s), 895 µs per choice turn; 84,760 decisions, 65% of them choice turns, mean K 5.95. Batching the net call on one CPU core gives at most ×1.23 (B 8) and is slower past B 32. On the GPU, batching projects actor ×4.89 / ×5.14 / ×5.03 at B 32 / 256 / 1024, each capped by the learner at a run speedup of ×3.56 (60M log: 0.55 h waiting vs 0.21 h learning). Verdict: build (over the 1.5× stop rule).
- **Alternatives:** None — measurement.
- **Rationale:** The projection charges each decision its share of one batched call (cost ÷ B). That holds only if an actor keeps working while it waits, i.e. plays several hands at once. With one hand per actor, a decision costs 129 µs + 0.65 × the round trip, so the round trip must be under about 895 µs to break even and about 110 µs for ×3.56; one GPU call at B 32 alone is about 760 µs. The projection also leaves out the send-and-reply trip between processes and the GPU shared with the learner. ×3.56 is a ceiling, not a forecast; the round-trip probe (actor-throughput piece 1b) measures the real rate.
- **Reference:** results/specialist_explore/4p1d_throughput_ceiling_teapot_dev_s60_seed14.json (commit `594a8a0`); scripts/throughput_ceiling.py; tests/test_throughput_ceiling.py.
- **Revisit if:** the round-trip probe lands, the actor code changes, or teapot's GPU changes.

## 2026-11-23 — Round-trip probe: the no-build rule waits for one bulk-message variant
- **Decision:** The stage plan's rule "the round-trip probe's best learner-on setting under 1.5×: no build" now applies only after one bulk-message variant also runs. In that variant, an actor sends all its ready requests as one message, and the server sends one reply per actor. The server still runs the net on whatever has arrived, with no minimum batch. No build if the bulk variant's best learner-on setting is also under 1.5×.
- **Alternatives:** Accept "no build" from the per-request probe: rejected, because that probe measures one transport design, not GPU batching. A minimum batch size with a timeout: rejected, because it shrinks only the net's share per request and leaves message handling as the cap. Rewrite the engine in Rust: deferred, because engine time is 6–18% of a decision and the learner cap (×3.56) sits below the Python engine's limit (about ×5.5).
- **Rationale:** The per-request probe stays near 10,500 decisions/s at every hands value, with a mean batch near 10 and a round trip that grows with hands. That pattern shows a one-at-a-time step in front of the net, inferred at about 140 µs per request. Bulk messages pay that step once per message, not once per request.
- **Reference:** results/specialist_explore/4p1d_round_trip_teapot_dev_s60_seed14.json (commit `2becb70`); scripts/round_trip_probe.py. The 140 µs figure is inferred; the bulk run's server timing split measures it.
- **Revisit if:** The bulk run's timing split shows the limit on the actor side. Reconsider Rust if a later milestone raises the learner cap and engine time measures as the limit.

## 2026-11-24 — Finding: round-trip probe, one central GPU server, per-request and bulk, teapot
- **Decision:** Recorded on teapot, dev seed 14, 24 fake actors (129 µs own work per decision, 65% choice turns), one GPU server, learner on the other process, 60 s per setting. Per-request (`2becb70`): about 10,500 decisions/s at every hands value, ×0.31 or less. Bulk, one message per actor pass (`fbf84e8`, clean tree): best learner-on setting is hands 16 at 15,470 decisions/s, run ×0.46 against today's 33,587 (mean batch 20.4, round-trip median 32.6 ms, learner slowdown ×1.03). Verdict for this design: no build (under ×1.5).
- **Alternatives:** None — measurement.
- **Rationale:** The server's own time per choice turn at the best setting is about 100 µs (net 58, unpack 22, reply 2, other 18), and 24 × 0.647 × 100 µs = 1,551 µs per actor decision, which matches the measured rate: one server process is the limit. The learner raises the net call by about 75% (681 → 1,189 µs per batch at hands 16). Unpack costs about 24 µs per message plus 11 µs per request (inferred from the two runs). The ceiling rows (763 / 3,403 / 18,242 µs per call at B 32 / 256 / 1,024) give about 385 µs per call plus about 12 µs per decision, so one server's floor is near 25–30 µs per choice turn, about ×1.5 at best. Earlier statements are corrected here: "about 30 µs per request caps near ×1.5" and "about 2 µs per decision at large batch" were both wrong. Where the 30.8 ms of the round trip not spent in batch work goes is not measured; reply-feeder threads are inferred.
- **Reference:** results/specialist_explore/4p1d_round_trip_teapot_dev_s60_seed14.json (`2becb70`); results/specialist_explore/4p1d_round_trip_bulk_teapot_dev_s60_seed14.json (`fbf84e8`, not yet committed); results/specialist_explore/4p1d_throughput_ceiling_teapot_dev_s60_seed14.json; scripts/round_trip_probe.py; tests/test_round_trip_probe.py.
- **Revisit if:** the server code changes, the net changes size, or teapot's GPUs change.

## 2026-11-24 — Round-trip probe: no-build reopened for two other designs
- **Decision:** The no-build verdict stands for one central server. Two more probes run before the actor-throughput build is dropped: N servers (`--servers`), and a net in each actor (`--actor-net`). Same rule: build only if the best learner-on setting reaches ×1.5.
- **Alternatives:** Stop now: rejected, because the timing split shows one Python core as the limit, and both designs remove it. The reply-path timestamp test: deferred, because it explains only the design being dropped. Game on the GPU: rejected, because the learner cap (×3.56) is below what the net-in-each-actor design can reach on paper, and an engine rewrite is out of stage scope. Shared-memory transport (Sample Factory §3.3): deferred, used only if the multi-server probe shows unpack as the limit.
- **Rationale:** About 100 µs per choice turn of single-core server work matches the measured rate exactly (see the 2026-11-24 Finding). Several inference processes on one machine is standard practice: "2 to 4 policy worker instances easily saturate the rollout workers with actions" (Sample Factory §3.1). Actors scoring their own moves on a GPU is DouZero's design: one shared-memory model per GPU, 5 actor processes per device, one forward per decision (`dmc.py`, `utils.py`). Central inference's known cost is the per-step round trip, hidden by many environments per actor (SEED RL §3).
- **Reference:** the 2026-11-24 Finding above; library `petrenko-2020-sample-factory`, `espeholt-2019-seed-rl-central-inference`, `zha-2021-douzero-deep-monte-carlo` (actor placement, read 2026-11-24).
- **Revisit if:** both probes' best learner-on setting is under ×1.5: then no build, with no further transport variants.

## 2026-11-25 — Finding: round-trip probes, several servers and a net in each actor, teapot
- **Decision:** Recorded on teapot at `fda0886` (clean tree), dev seed 14, 24 fake actors (129 µs own work per decision, 65% choice turns), 60 s per setting, learner on unless noted. Baseline 33,570 and 33,624 decisions/s on the two runs (33,587 on 2026-11-24). Several servers, bulk messages, hands 16 (servers on GPUs: decisions/s, run): 1 on 1: 11,059, ×0.33; 2 on 1: 21,944, ×0.65; 2 on 2: 25,082, ×0.75; 4 on 2: 44,203, ×1.32; 8 on 2: 35,126, ×1.05. Verdict: no build. Net in each actor, 2 GPUs, no server (hands: decisions/s, actor, run, learner slowdown, GPU memory GB): 16: 67,477, ×2.01, ×2.01, ×1.37, 8.0 / 6.9; 32: 121,105, ×3.60, ×2.31, ×1.54, 8.3 / 7.2; 64: 148,676, ×4.42, ×3.07, ×1.16, 10.2 / 9.1; 32 learner off: 133,758, ×3.98, ×3.56 (learner cap). Verdict: build (over ×1.5 at every hands value).
- **Alternatives:** None — measurement.
- **Rationale:** Two servers on one GPU get most of the gain of two on two GPUs, so each server process, not the GPU, was the limit. Past 4 servers the gain falls: at 8, server net share rises to 86%, the mean batch drops to 7.3, and the learner slows ×1.23. A net in each actor removes the server and its round trip (median 4.0 ms at hands 16 against 10.3 ms at 4 servers). Learner slowdown is not monotonic in hands (×1.37, ×1.54, ×1.16), so each row's single 60 s reading is noisy, and hands 64's ×3.07 rests partly on a low reading; the worst reading, ×1.54, still caps the run at ×2.31, over ×1.5. The one-server row read 11,059 against 15,470 on 2026-11-24 at the same setting, with the same baseline: run-to-run spread in that row of about 30%, not explained. Limits: the engine is a busy-wait; no weight copy from the learner to the servers or to each actor's net (2,323,457 weights, about 9.3 MB per copy); GPU memory counts everything on each GPU.
- **Reference:** results/specialist_explore/4p1d_round_trip_bulk_servers_teapot_dev_s60_seed14.json and results/specialist_explore/4p1d_round_trip_actor_net_teapot_dev_s60_seed14.json (`fda0886`, not yet committed); scripts/round_trip_probe.py (`gpu_actor_loop`, `--servers-grid`, `--actor-net`); tests/test_round_trip_probe.py. Gate at `fda0886` on teapot: suite 608 passed, 1 skipped; mutation check running when this was written, result appended below.
- **Mutation check result (teapot, `fda0886`):** 49 bugs planted, 0 missed by every gate (`results/specialist_explore/mutation_check_arms_cuda.json` on teapot). Not planted on a CUDA machine: "train script accepts cuda with no GPU" (caught on the laptop).
- **Revisit if:** the weight-copy probe lands, the net changes size, or teapot's GPUs change.

## 2026-11-25 — Actor throughput: build with a net in each actor
- **Decision:** The actor-throughput build uses the net-in-each-actor design: each actor process scores its own hands' choice turns in one net call per pass on a GPU, actors spread over teapot's 2 GPUs, no inference server (Nate, 2026-11-25). The first build piece is the weight-copy design and a probe of its cost; how often actors take the learner's weights is open until then.
- **Alternatives:** Several servers: rejected, best ×1.32, under ×1.5. Shared-memory transport to servers (Sample Factory §3.3): not needed, since the chosen design has no transport. One shared model per GPU that the actors on it read (DouZero's layout): open, a candidate for the weight-copy piece, since it makes 2 copies per update instead of 24.
- **Rationale:** The only design over ×1.5 (×2.01 to ×3.07 learner on; see the Finding above). It is DouZero's actor placement, plus batching across hands. Its unmeasured cost is the weight copy: 24 copies of about 9.3 MB per learner update at about 50 updates/s would be about 11 GB/s, so copying every update is unlikely to be free; copying less often means actors play with older weights.
- **Reference:** the 2026-11-25 Finding above; library `zha-2021-douzero-deep-monte-carlo` (actor placement), `petrenko-2020-sample-factory`.
- **Revisit if:** the weight-copy probe pulls the best learner-on setting under ×1.5, or the mutation check at `fda0886` misses a round-trip bug.

## 2026-11-25 — Arms: the classifier head trains on HL-Gauss labels, σ = 0.75
- **Decision:** Set 9's classifier head trains with HL-Gauss smoothed labels over the three placement classes (bins centred 0, 1, 2; σ = 0.75), not one-hot. Settles the label form left open by "Arms: the loss arm is one classifier-head run; Gaussian NLL is not run" (2026-11-22). Spec part 18.
- **Alternatives:** One-hot labels (exact maximum likelihood; Q is then the expected score).
- **Rationale:** In the source, HL-Gauss beat MSE and Two-Hot did not; a one-hot 3-class label is the Two-Hot case, since the return sits exactly on a bin. Cost: a fully fit Q is 0.367 + 0.633·E[r], a rising line, so the action chosen is unchanged but Q is off the control's 0–2 scale. Transfer limit as in the 2026-11-22 entry: the source tests TD targets, not Monte-Carlo returns.
- **Reference:** Farebrother et al. 2024, ICML, Fig. 4 and eq. 3.3 (σ/ς = 0.75 default). Shelved: ~/os/knowledge/library/big-two-ai/farebrother-2024-stop-regressing-classification.md.
- **Revisit if:** the head wins (the one-hot run follows, per the 2026-11-22 entry).

## 2026-11-25 — Arms: the heuristic chair's decisions are not stored as samples
- **Decision:** In heuristic-chair runs (`--heuristic-chair`), the seat the heuristic plays is not recorded; only the net's seats feed the learner. Settles the item left open in the stage plan ("whether the heuristic chair's own decisions are stored as samples"). Built in `self_play_hand` (src/stacker/dmc.py), checked by the chair gates in tests/test_dmc.py.
- **Alternatives:** Store the chair's decisions too (25% more samples per hand, but returns from the heuristic's policy). Store them with an importance-sampling correction: not possible, since the heuristic samples internally (random deals in `beat_chance`) and gives no action probabilities.
- **Rationale:** DMC trains Q toward the hand's Monte-Carlo return. A return that follows the heuristic's moves estimates the heuristic's value, not the net's; averaged in, it pulls the net's Q toward the heuristic's values. Sutton & Barto: such returns "have the wrong expectation … and so cannot be averaged to obtain v_π" without reweighting. Cost: the chair arm gets 3 recorded seats per hand against the control's 4, so at equal updates it plays about 33% more hands; at equal samples it sees fewer hands. Limit: the chair still shapes the returns of the net's own decisions as part of the table; that effect is the arm being tested, not removed. Pairing with the control holds for the deal only, not for the moves.
- **Reference:** library `sutton-2018-off-policy-monte-carlo` (§5.5, p. 104, read 2026-11-25).
- **Revisit if:** the chair arm wins and a version that learns from the heuristic (e.g. a separate imitation term) is proposed.

## 2026-11-25 — Finding: sets 1 and 2, the RMSprop control, teapot (written 2026-12-01, retroactive)
- **Decision:** Recorded. Set 1: `4p1d_dmc_teapot_a24_u93750_seed20`, 300M samples, 4.5 h training. vs heuristic −0.70 at 0, +0.12 at 120M, +0.19 at 200M, +0.219 [+0.199, +0.239] at 300M; vs greedy about 0.85 from 100M on (0.81–0.91 checkpoint to checkpoint). Arm length set at 37,500 updates, 120M (Nate). Set 2: seeds 21 and 23 at 120M, 1.6 h each. Control band at 120M vs heuristic +0.113 (seed 20), +0.104, +0.094; vs greedy +0.856, +0.864, +0.864.
- **Alternatives:** None — measurement.
- **Rationale:** Greedy saturates near 100M and cannot rank arms past it; the heuristic still climbs at 300M, so it is the field that separates arms. Seed spread at 120M (0.019 vs heuristic) is about the width of one arm's CI.
- **Reference:** `results/specialist_explore/runs/<run>/`; `arms_6_repeat.png`; notebook 2026-11-25.
- **Revisit if:** a later actor or code change moves the control curve (same-curve check).

## 2026-11-26 — Arms: two mixed tables; the learned-net table waits for the final nets
- **Decision:** Each contending net (controls seeds 20, 21, 23; W1024 lr3e-4 seeds 20 and 21; W512 lr3e-4; Adam lr3e-4; W512 lr1e-3) plays two mixed tables on dev deals (seed 22, 1,000 deals, checkpoints 35,000 / 36,250 / 37,500): styles (heuristic, greedy, the 60M seed-20 net at 18,750) and weak (random, greedy, heuristic). Each is read only as arm minus control, beside the heuristic label, never in it. The styles table's net seat changes from control seed 20 at 37,500 to the 60M net; the one finished run on the old seat (W1024 lr3e-4) is rerun. A table of learned nets only (cross-play) is not run on the arms; it runs on the final nets (Nate, 2026-11-26).
- **Alternatives:** Old net seat (control seed 20): rejected, it seats control seed 20 opposite an exact copy of itself. Learned-net table now (60M, 300M control, 10M same-curve nets): deferred, because every learned net outside the comparison is seed-20 lineage, so it would measure nets against near-copies of each other and of seed-20 arms. Weak table random, random, greedy: replaced by random, greedy, heuristic. Strength-ladder and lopsided tables: deferred.
- **Rationale:** Self-play nets can fit their own training partners; partners trained apart expose it (Lanctot 2017 §4.1, Table 1: R_- up to 0.72, task-dependent). The weak table tests whether a net exploits weak play rather than only playing safe. The ranking holding across tables, not one score, is what counts. Limit: the 60M net shares initial weights with control seed 20 and the W512 seed-20 arms (checkpoint 0 byte-identical, diverged by 1,250 updates).
- **Reference:** library `lanctot-2017-joint-policy-correlation` (§4.1, Table 1); scripts/evaluate_checkpoints.py (`MIXED_TABLES`, `mixed_table_field`).
- **Revisit if:** control seed 20's styles score is an outlier against seeds 21 and 23, or the ranking flips between tables; at the final nets, the cross-play table uses nets from independent seeds and leaves each net's own run out of its field.

## 2026-11-26 — Finding: set 3 (width × rate grid), set 3b and set 10 (Adam), against the RMSprop control (written 2026-12-01, retroactive)
- **Decision:** Recorded. Arm minus its base's seed mean, end checkpoints 35000/36250/37500 (112–120M samples), 1,000 dev deals (seed 22), 95% bootstrap CI over deals. Heuristic / greedy / styles: W256 1e-4 −0.042 loses / −0.015 loses; W256 3e-4 +0.036 candidate / −0.030 loses; W512 3e-4 +0.045 candidate / −0.013 loses / +0.049 candidate; W1024 1e-4 +0.036 candidate / −0.002 tie; W1024 3e-4 +0.062 [+0.047, +0.076] candidate / +0.023 candidate / +0.060 candidate (seed 21: +0.057, +0.023); set 3b W512 1e-3 −0.067 loses / −0.050 loses; set 10 Adam 1e-4 +0.010 tie / +0.002 tie; Adam 3e-4 +0.054 [+0.039, +0.069] candidate / +0.010 tie / +0.064 [+0.056, +0.072] candidate. Training hours: W256 1.2, W512 1.55, W1024 3.85, Adam 1.55.
- **Alternatives:** None — measurement.
- **Rationale:** 3e-4 beats 1e-4 at every width; 1e-3 is past the useful step size at 512. Width helps at both rates. Adam 3e-4 leads the styles table. These results set the Adam base (next entry) and triggered the reuse arm (3e-4 beat 1e-4).
- **Reference:** `results/specialist_explore/arm_verdicts.csv`, `arms_*.png`; `scripts/plot_arms.py --arms results/specialist_explore/arms.json`.
- **Revisit if:** none; superseded as base by the Adam base.

## 2026-11-26 — Arms: base is Adam 3e-4 at width 512; the final net trains at 1024
- **Decision:** Replaces the 2026-11-22 re-base rule's "grid winner" base. Sets 5–9 (depth, history, ε, heuristic chair, classifier) run on width 512, Adam, lr 3e-4, compared against a 3-seed Adam base (seeds 20, 21, 23; 21 and 23 are new runs). Set 10 is done (both Adam rates ran). Set 11, the combined run, trains at width 1024 with Adam 3e-4 and every winner, and must be shown better than the same combination at 512 (paired, ≥3 seeds) before 1024 is kept. Arm settings tuned at 512 are unconfirmed at 1024 until then.
- **Alternatives:** Base W1024 RMSprop 3e-4, the grid's best cell (about 4 h per arm against 1.6 h, about 17 h more for 7 arms); base W512 RMSprop 3e-4 (smaller gain); compare every arm to the original control (later arms would sit on a net we would not keep).
- **Rationale:** Adam 3e-4 leads every field read so far: heuristic +0.054, styles table +0.064 [+0.056, +0.072], the highest of any arm. Width 1024 also wins (+0.062 heuristic, +0.060 styles, RMSprop) but costs 2.5× the hours, so arms are tuned on the cheaper 512 proxy. Each arm is still read against its own base, so its label does not depend on the final width. Transfer risk: under standard parametrization the best rate can move with width, and Adam 3e-4 has never run at 1024; depth and history size may also interact with width. Off-consensus note: 1024's advantage rests on one seed until W1024 3e-4 seed 21 lands; if that seed is not a candidate, set 11 stays at 512.
- **Reference:** Yang et al. 2022 (Tensor Programs V), Introduction: "in a Transformer, the optimal learning rate is stable with width in μP (right) but far from so in standard parametrization (left)." Godbole 2023 (tune the rate per architecture, quoted in the run-order entry). Results: `results/specialist_explore/arm_verdicts.csv`, styles-table files `*mixed-styles*`.
- **Revisit if:** Adam seed 21 or 23 is not a candidate against the original control (the base falls back to Nate's call); W1024 seed 21 is not a candidate (no 1024 final); the 1024 combined run loses to the 512 combined run (a rate check at 1024 becomes a question for Nate).

## 2026-11-28 — Arms: chair goes into set 11 only if it holds on a learned-net table
- **Decision:** The heuristic chair is a winner by the arm rule (candidate vs heuristic and greedy on seeds 20 and 21), but it goes into the combined run only if it ties or beats the Adam base on a new learned-net table: the test net with three strong nets from outside the comparison in the other seats (W1024 lr3e-4 seeds 20 and 21, the 300M RMSprop control). Tested: chair seeds 20 and 21 against the 3 base seeds, end checkpoints 35000/36250/37500, 1,000 dev deals (seed 22), same paired CI. Ties or wins → in. Loses → out, with the styles and nets results as the reason. Rule set before the table runs.
- **Alternatives:** Take chair by the arm rule as written (ignores the styles loss); drop it now on the styles loss alone (one table, one net seat); weight heuristic, greedy and styles equally.
- **Rationale:** Chair trains with the heuristic in one seat, so its heuristic win is the result most open to overfitting; greedy is an odd strategy and nearly flat across nets. It loses the styles table on both seeds (−0.022 [−0.031, −0.013], −0.014 [−0.023, −0.006]), a table that already holds heuristic and greedy, so the loss likely comes from the net seat. The deliverable plays humans and other nets, so play against learned opponents weighs most. Chair also costs 2.7× the training hours per sample and runs on today's actor only (no fast actor). Off-rule note: this adds a condition the 2026-11-22 combined-run rule does not have; it applies to chair only, because only chair trains against a fixed opponent. Opponent nets are not the base seeds, which are the comparison. Unsourced, judgment call.
- **Reference:** Results: `results/specialist_explore/arm_verdicts.csv`, seed-21 chair deals CSVs; this page: artifact `DugbiNLmcVv8oGs5EaU6sy` (final combination page).
- **Revisit if:** the nets table splits by seed (one chair seed loses, one ties): Nate's call; the final drops the 1024 width (the opponent nets would then be stronger than every test net).

## 2026-11-28 — Arms: near-best exploration forgone for this version
- **Decision:** Near-best exploration (explore among the top 2–3 moves by Q instead of a random legal move) is not built or run in this version; ε 0.05 is dropped too. Base exploration stays ε-greedy 0.01. Near-best is a possible follow-up.
- **Alternatives:** Build near-best now (a picker, gates, a mutation check, ~1.6 h per seed and a second seed); run ε 0.05 only.
- **Rationale:** Exploration is a small lever here: ε 0.01 → 0 costs only 0.013–0.023 vs heuristic and greedy, and the styles table already looks noisy at that scale. DouZero's ε-greedy 0.01 worked for a similar card game. Near-best needs new machinery for a likely small gain. Expert iteration, if adopted, makes a search choose the training moves, which would largely replace a near-best picker.
- **Reference:** `results/specialist_explore/arm_verdicts.csv` (ε 0 arm); Zha et al. 2021 (DouZero), ε 0.01.
- **Revisit if:** the expert-iteration decision at `belief_search` comes up (near-best is weighed there if ExIt is ruled out); opponent mixing (heuristic + past checkpoints as training opponents) gets weighed in the same discussion.

## 2026-11-29 — Finding: sets 5–9 and sample reuse, against the Adam base (written 2026-12-01, retroactive)
- **Decision:** Recorded. Arm minus its base's seed mean, end checkpoints 35000/36250/37500 (112–120M samples), 1,000 dev deals (seed 22), 95% bootstrap CI over deals. Adam base seeds vs heuristic +0.157, +0.158, +0.151. Heuristic / greedy / styles / nets: depth 3 −0.007 tie / −0.017 loses / −0.017 loses; depth 8 −0.016 loses / +0.016 candidate / −0.009 loses; window 0 (seeds 20, 21, 23) heuristic +0.002, +0.006, +0.009 tie, nets −0.016 loses, +0.002 tie, −0.016 loses; window 96 −0.013 tie / +0.002 tie / −0.011 loses; ε 0 −0.013 tie / −0.023 loses / −0.008 loses; chair (seeds 20, 21) heuristic +0.033, +0.052, greedy +0.051, +0.035, styles −0.022, −0.014 loses, nets −0.067, −0.050 loses; classifier head (seeds 20, 21) heuristic +0.016 candidate, +0.008 tie, greedy and styles tie; reuse (seeds 20, 21) heuristic +0.011, −0.014 tie, greedy −0.047, −0.024 loses, styles −0.008 tie, −0.014 loses. Training hours: base 1.56, depth 3 1.39, depth 8 1.90, window 0 1.23, window 96 2.55, ε 0 1.56, chair 4.22 (seed 21 6.97, shared box), classifier 1.59, reuse 1.95.
- **Alternatives:** None — measurement.
- **Rationale:** No arm is a winner on the fields that decide it. Chair's greedy gains do not carry to learned opponents; window 0 ties the heuristic but loses nets. `arms_adam_verdicts.csv` labels chair "winner" on heuristic and greedy; it stays out under the 2026-11-28 nets rule (see the 2026-12-01 chair correction).
- **Reference:** `results/specialist_explore/arms_adam_verdicts.csv`, `arms_adam_*.png`.
- **Revisit if:** the base changes.

## 2026-11-29 — Finding: the learned-net table (nets) (written 2026-12-01, retroactive)
- **Decision:** Recorded. Seats: the net under test, plus W1024 RMSprop lr3e-4 seed 20, W512 RMSprop lr3e-4 seed 20 and the 300M RMSprop control (all outside the Adam comparison), rotated over each deal. Scored for the 3 Adam base seeds, chair seeds 20/21, window 0 seeds 20/21/23 and W1024 Adam seeds 20/21/23. The script refuses a run that sits in one of the table's own seats.
- **Alternatives:** Seat the 3 base seeds (they are the comparison); seat independent-seed nets only (none strong enough existed).
- **Rationale:** Every opponent net is seed-20 lineage (shared starting weights), which could favour seed-20 nets. Dropping base seed 20 from the comparison (`arms_adam_base2123`) moves nets results by about +0.004 (W1024 seed 20 +0.014 → +0.018; chair seed 20 −0.067 → −0.063); no nets verdict changes.
- **Reference:** `scripts/evaluate_checkpoints.py` (`MIXED_TABLES["nets"]`); `results/specialist_explore/runs/<run>/*mixed-nets*`; `arms_adam_base2123_verdicts.csv`.
- **Revisit if:** the final nets get the planned independent-seed cross-play table.

## 2026-11-29 — Arms: heuristic chair stays out of set 11
- **Decision:** The heuristic chair does not go into the combined run. It lost the learned-net table on both seeds, so the 2026-11-28 rule keeps it out. Correction to that entry: the nets-table opponents were W1024 lr3e-4 seed 20, W512 lr3e-4 seed 20 and the 300M RMSprop control (not W1024 seeds 20 and 21).
- **Alternatives:** Take chair by the arm rule (candidate vs heuristic and greedy on both seeds); Nate's call on a split (did not arise).
- **Rationale:** Nets table, chair minus the 3 Adam base seeds, end checkpoints 35000/36250/37500, 1,000 dev deals: seed 20 −0.067 [−0.076, −0.057], seed 21 −0.050, both "loses". Styles also loses on both seeds (−0.022, −0.014). Its heuristic (+0.033, +0.052) and greedy (+0.051, +0.035) gains do not carry to learned opponents; training beside the heuristic likely tunes the net to beat simple bots (inference).
- **Reference:** `results/specialist_explore/*adam-lr3e-4-chair_eval_dev_n1000_seed22_mixed-nets_ckpt35000-36250-37500*`; `stacker.arms.arm_verdict`; arms page artifact `DugbiNLmcVv8oGs5EaU6sy`, figure 1c.
- **Revisit if:** the deliverable's main opponent becomes rule-based bots rather than people and nets.

## 2026-11-29 — Arms: history window stays at 15
- **Decision:** Window 0 does not go into the combined run; the history window stays at 15. The rule set before the data (2026-11-28, Nate): window 0 goes in only if all 3 seeds tie or beat the base on heuristic, styles and nets.
- **Alternatives:** Window 0 on its heuristic ties alone (cheaper input, simpler net).
- **Rationale:** Heuristic ties on all 3 seeds (+0.002, +0.006, +0.009), but nets loses on seeds 20 and 23 (−0.016 [−0.024, −0.008] and −0.016) and ties on 21 (+0.002); styles loses on seed 20 (−0.010). Against learned opponents the move history carries some value.
- **Reference:** `scratch/window0_verdicts.py`; `results/specialist_explore/*adam-lr3e-4-window0*mixed-nets*`, `*mixed-styles*`.
- **Revisit if:** a later net is input-bound on speed (window 0 shrinks each decision's input), or the belief_search milestone supplies history some other way.

## 2026-11-29 — Arms: set 11 is the base config at width 1024; no leave-one-out
- **Decision:** The combined run is width 1024, Adam lr 3e-4, every other setting at its base (depth 5, history 15, ε-greedy 0.01, MSE head, no chair, no reuse), on today's actor. No arm is a winner, so the 2026-11-22 leave-one-out rule has nothing to test. 1024 is kept only if it beats 512 under the 2026-11-26 rule.
- **Alternatives:** Add the near-misses (classifier head, window 0) anyway; stay at 512 and skip the width comparison.
- **Rationale:** Every arm tied or lost against the Adam base; width 1024 is the only setting with a repeated gain (+0.062 and +0.057 vs heuristic, RMSprop, seeds 20 and 21). Off-consensus note: 1024 has never run with Adam, so the width comparison is the first test of this exact config. The fast actor stays off: it made samples more slowly, not faster (notebook, 2026-11-25), so chair's exclusion does not change the actor.
- **Reference:** final-combination page (`final.html` in artifact `DugbiNLmcVv8oGs5EaU6sy`); `results/specialist_explore/arm_verdicts.csv`.
- **Revisit if:** the 1024 run loses to 512 (a rate check at 1024 goes to Nate), or its loss blows up.

## 2026-11-30 — Finding: set 11, width 1024 against 512 under Adam (written 2026-12-01, retroactive)
- **Decision:** Recorded. W1024 Adam 3e-4 seeds 20/21/23, 120M, 3.9 h each. Arm minus its base's seed mean, end checkpoints 35000/36250/37500 (112–120M samples), 1,000 dev deals (seed 22), 95% bootstrap CI over deals. Per seed vs the 512 base mean: heuristic +0.016, +0.023, +0.035; greedy +0.020, +0.011, −0.021; styles +0.013, +0.017, +0.019; nets +0.014, +0.020, +0.030. Paired by seed (W1024 seed N − W512 seed N, two-level bootstrap over seeds then deals): heuristic +0.025 [+0.010, +0.041] passes; greedy +0.003 [−0.029, +0.026] does not; styles +0.017 [+0.007, +0.025] passes; nets +0.021 [+0.007, +0.034] passes.
- **Alternatives:** None — measurement.
- **Rationale:** 1024 gains a quarter of its RMSprop gain (+0.062), likely because Adam already raised the 512 base (inference). Greedy is flat, pulled down by seed 23.
- **Reference:** `results/specialist_explore/width_paired.csv` (`scripts/width_paired.py`); `arms_adam_verdicts.csv`.
- **Revisit if:** the 300M long run shows 1024 stalling below 512.

## 2026-11-30 — Arms: the final net trains at width 1024
- **Decision:** Width 1024 is kept for the final config (Adam lr 3e-4, every other setting at its base). The 2026-11-26 width rule is met: the combined config at 1024 beats the same config at 512 on 3 seeds.
- **Alternatives:** Stay at 512 (2.4× cheaper per sample, 1.6 h vs 3.9 h per 120M); hold out for a pooled paired test across the 3 seed pairs.
- **Rationale:** Each 1024 seed minus the 3 Adam 512 base seeds, end checkpoints 35000/36250/37500, 1,000 dev deals (seed 22), 95% CI. Heuristic: +0.016, +0.023, +0.035, all candidate. Styles: +0.013, +0.017, +0.019, all candidate. Nets: +0.014, +0.020, +0.030, all candidate. Greedy splits: +0.020 candidate, +0.011 tie, −0.021 loses (seed 23); greedy is a secondary field (2026-11-22, 2026-11-28). The gain is a quarter of 1024's RMSprop gain (+0.062), likely because Adam already raised the 512 base (inference). Off-rule note: the verdicts are per seed against the base mean, not a pooled paired test; Nate accepted them (2026-11-30).
- **Reference:** `results/specialist_explore/*width1024-adam-lr3e-4*`; `stacker.arms.arm_verdict`; final-combination page (`final.html`, artifact `DugbiNLmcVv8oGs5EaU6sy`), "Set 11 landed".
- **Revisit if:** the 300M long run shows 1024 stalling below 512's curve, or the dashboard's inference budget cannot hold a 6.6M-weight net.

## 2026-12-01 — Correction: chair is judged on greedy and nets, not heuristic
- **Decision:** Correction to 2026-11-28 and 2026-11-29 (chair). The 2026-11-22 arms table judges chair on greedy and net against net, because chair's heuristic field is contaminated (it trains beside the heuristic). The entries cited its heuristic gains as support; they should not count. Outcome unchanged: chair loses nets on both seeds and stays out. `arms_adam_verdicts.csv` labels chair "winner" on heuristic and greedy because the script applies the generic rule and does not know the chair exception.
- **Alternatives:** None — correction.
- **Rationale:** Applying the rule set before the data.
- **Reference:** stage plan Stage 5 arms table, chair row; 2026-11-29 Finding on sets 5–9.
- **Revisit if:** none.

## 2026-12-01 — Correction: window 0 tested whether the history helps
- **Decision:** Correction to 2026-11-29 (history window). Window 0's purpose in the arms table was to test whether the LSTM history is used at all; a tie means it is not. Read that way: the heuristic ties, but nets loses on seeds 20 and 23, so the history carries value against learned play. The entry framed window 0 as a cost cut; the outcome (history stays at 15) is unchanged.
- **Alternatives:** None — correction.
- **Rationale:** Matching the entry to the pre-set hypothesis.
- **Reference:** stage plan Stage 5 arms table, history row.
- **Revisit if:** none.

## 2026-12-01 — Correction: the width test was chosen after the data
- **Decision:** Correction to 2026-11-26 and 2026-11-30 (width). The 2026-11-26 rule asked for a paired comparison on ≥3 seeds. The 2026-11-30 entry kept 1024 on per-seed labels against the 512 base mean; the paired test (`scripts/width_paired.py`, seed-by-seed pairs, two-level bootstrap) was built after the per-seed results were seen. It passes on heuristic, styles and nets, not on greedy (2026-11-30 Finding). Off-rule note: a method chosen after the data; the paired result agrees with the per-seed reading, so no decision changes.
- **Alternatives:** None — correction.
- **Rationale:** Recording a post-data method change (standards §2).
- **Reference:** `results/specialist_explore/width_paired.csv`.
- **Revisit if:** none.

## 2026-12-01 — Arms: lr 3e-4 is not tuned at width 1024 (known limitation)
- **Decision:** The final config runs Adam 3e-4 at width 1024 with no rate check at 1024. Under standard parametrization the best rate can move with width (Yang 2022, cited 2026-11-26), so 1024's gain may be understated or overstated. Not tested this stage.
- **Alternatives:** A rate pair (1e-4, 1e-3) at 1024 now (about 8 h).
- **Rationale:** Budget; 1024 already passes at the 512-tuned rate.
- **Reference:** 2026-11-26 entry; Yang 2022.
- **Revisit if:** the 1024 long run stalls or its loss is noisier than 512's.

## 2026-12-01 — Arms: width 1024 kept, the fields judged together
- **Decision:** Amends 2026-11-30. 1024 stays: it passes the paired test on heuristic, styles and nets. Nate judges the fields together, greedy least (it saturates near 100M; 2026-11-25 Finding). The next stage's confirm pre-registers a W512 arm beside the 1024 config.
- **Alternatives:** Require all four fields; stay at 512 (2.5× cheaper per sample).
- **Rationale:** Greedy cannot rank strong nets; the three fields that can agree.
- **Reference:** 2026-11-30 Finding on set 11.
- **Revisit if:** the confirm's W512 arm matches or beats 1024.

## 2026-12-01 — M4: the 300M long run is M4's explore step
- **Decision:** The 300M run at the final config is M4 `specialist` step 0. It uses seed 20 and dev deals (seed 22). It makes no claims. M3 stays closed as recorded.
- **Alternatives:** A stage 6 in `specialist_explore`.
- **Rationale:** The manifest puts explore → pre-register → confirm inside each milestone. This run only sets run length L for the confirm.
- **Reference:** None — judgment call.
- **Revisit if:** none.

## 2026-12-01 — M4: the long run trains W1024 only
- **Decision:** The long run has one arm, W1024 Adam 3e-4, to 300M. Both confirm arms (W1024, W512) train to the same L.
- **Alternatives:** A W512 Adam 300M run beside it (about 5 h).
- **Rationale:** One L for both arms keeps the width comparison sample-matched. The confirm's W512 arm answers the 2026-11-30 revisit-if ("1024 stalling below 512") on test seeds. Only an early warning on dev is lost; W512 Adam curves to 120M already exist (3 seeds).
- **Reference:** None — judgment call.
- **Revisit if:** the 1024 curve stalls or falls before 300M.

## 2026-12-01 — M4: confirm runs are scored at the final checkpoint at a fixed L
- **Decision:** Each confirm seed trains to L and is scored at its last checkpoint. There is no best-checkpoint selection.
- **Alternatives:** The best of the last k checkpoints on dev deals. Weight averaging (deferred: rule 6 would need its own ablation against vanilla).
- **Rationale:** The best score across training is a biased estimate. L is chosen on dev (seed 20, dev deals), so the test seeds and sealed deals see no selection.
- **Reference:** Machado et al. 2018, JAIR, §4.1: "the best score achieved across training is a statistically biased estimate of an agent's best performance" (peer-reviewed; library `machado-2018-revisiting-ale-evaluation`).
- **Revisit if:** the long-run curve is unstable late (large drops from checkpoint to checkpoint).

## 2026-12-01 — M4: budget cuts that leave every claim unchanged
- **Decision:** The long run scores every 2nd checkpoint (every 2,500 updates, about 38). The exploitability rung runs on the 3 W1024 confirm nets only.
- **Alternatives:** All 76 checkpoints; best response on all 6 confirm nets.
- **Rationale:** Saves about 7.5 teapot hours. The ladder gate is for the pre-registered config. The W512 arm exists only for the paired width test.
- **Reference:** None — judgment call.
- **Revisit if:** L is hard to read from the coarser curve.

## 2026-12-01 — Closing: the "unverified" tag on actor placement (2026-11-17)
- **Decision:** The 2026-11-17 entry's open library step (DouZero's actor placement, SEED RL) is closed by the 2026-11-24 and 2026-11-25 entries. No decision changes.
- **Alternatives:** None — closing entry.
- **Rationale:** The log is append-only, so the old tag stays and this entry closes it.
- **Reference:** library `zha-2021-douzero-deep-monte-carlo`, `espeholt-2019-seed-rl-central-inference`, `petrenko-2020-sample-factory` (read 2026-11-24).
- **Revisit if:** none.

## 2026-12-01 — M7: stackerbot.org replaces the GitHub Pages dashboard
- **Decision:** M7 `dashboard` is now the playable site stackerbot.org (`web/`, branch `web-app`), not a GitHub Pages page with results, ask-the-engine and state view. It stays a software add-on: nothing it produces is evidence, and it never touches seeds 0–2 or sealed deals. Slug kept as `dashboard`.
- **Alternatives:** Build the Pages dashboard as planned (plan §5, M7) beside the site.
- **Rationale:** The site already exists and is live; a second front end for the same models is duplicate work. Results stay in `results/` and the writeup.
- **Reference:** None — judgment call.
- **Revisit if:** the writeup needs an interactive results page the site cannot host.

## 2026-12-01 — M7: placeholder net on stackerbot.org before M4
- **Decision:** Until M4's confirm, the site's net seat runs the M3 final config, seed 23, `checkpoint_037500` (120M samples, dev only), labelled as a placeholder, at 4p1d tables only, and off the leaderboard. It makes no strength claim. Seeds 20 and 21 are copied for a possible seed ensemble later; not built.
- **Alternatives:** Wait for the M4 confirmed specialist; a 3-seed ensemble now.
- **Rationale:** Lets the site's net path be built and tested now. Seed 23 led on heuristic (+0.035) and nets (+0.030) on dev; the lead is probably within noise, so this is a mild best-of-3 that claims nothing.
- **Reference:** M3 stage 5 Findings (2026-11-30, 2026-12-01).
- **Revisit if:** M4 confirms (swap in the confirmed net).

## 2026-12-01 — M7: nets are served by a Python sidecar running ONNX
- **Decision:** The site serves a net through a long-running Python process: Node sends the raw observation as one JSON line; Python adapts it to `Observation`, encodes with `encode.py`, scores with ONNX Runtime on the exported net, and returns the move index.
- **Alternatives:** (A) the same sidecar with torch; (B) ONNX Runtime inside Node with `encode.py` ported to JS; (C) ONNX Runtime in the browser.
- **Rationale:** The boundary sits at the observation, which changes only with the rules, so the M4 specialist, M5 search and M6 generalist (maybe a transformer with its own encoder) reuse it with no JS port and no encoder parity risk. A: torch plus the net peaks at 270 MB on the laptop against about 580 MB free and no swap on the droplet. B: a JS encoder per model. C: the tab would need the bot's hidden hand.
- **Reference:** None — judgment call (memory measured 2026-12-01).
- **Revisit if:** the droplet probe shows ONNX Runtime does not fit, or Python on the droplet becomes a burden.

## 2026-12-01 — M7: `web/net` runs on its own Python 3.14 environment
- **Decision:** `web/net/` is its own uv project on Python 3.14: runtime dependencies `numpy` (research pin) and `onnxruntime`; dev group `torch`, `onnx`, `onnxscript`, `pytest`. It imports `src/stacker` by path. The droplet installs runtime only.
- **Alternatives:** Lower the root project to 3.14; wait for an onnxruntime 3.15 wheel.
- **Rationale:** onnxruntime 1.32 has no cp315 wheel. `src/stacker` runs on 3.14 (checked). Lowering the root rebuilds the environment M4 runs in. A separate serving env also matches the droplet exactly and keeps torch off it.
- **Reference:** None — judgment call.
- **Revisit if:** onnxruntime ships a cp315 wheel.

## 2026-12-01 — M4: ladder rung 4 is BR exploitability against the heuristic's, and it does not gate
- **Decision:** The top rung is approximate exploitability: a best response (BR) trained in 1 seat against 3 frozen copies of the specialist; its 1v3 edge is the specialist's exploitability. A second BR with the same settings is trained against 3 heuristic copies. The rung passes if the per-deal paired difference (heuristic BR's edge minus specialist BR's edge, same sealed deals, all seat rotations) has a 95% bootstrap CI lower bound above 0. M4's pass or fail rests on rungs 1–3 (random, greedy, heuristic). A rung-4 fail is reported as a limitation and analyzed afterward; it does not block M4 and is not rescued. Settled before any BR result exists.
- **Reopens:** Plan §3 rule 3 (ladder gate), for this rung only.
- **Alternatives:** A pre-registered margin δ on the edge's CI upper bound (δ arbitrary); report-only with no pass rule; the literal rule-3 reading, specialist 1v3 against 3 BR copies (not what a BR optimizes).
- **Rationale:** Comparing against a known agent keeps rule 3's "CI lower bound > 0" form with no invented threshold. A learned BR is only a lower bound on exploitability (Timbers 2022 §3), so a gate on it would be soft: a pass could come from an undertrained BR. No Big 2 exploitability number exists to compare against (Patwa 2026 reports none).
- **Reference:** Timbers et al. 2022, arXiv 2004.09677, §2.2 (δi, NashConv), §3 ("the approximate exploitability is a lower bound on the true value"); 2-player only, the 1-vs-3-frozen extension is ours. Patwa 2026, arXiv 2605.28863, §5.3. Library: `timbers-2022-approximate-exploitability.md`, `patwa-2026-big2-self-play-rl.md`.
- **Revisit if:** the dev BR curve has not flattened by its budget (the lower bound is then too loose to compare).

## 2026-12-01 — M4: BR settings
- **Decision:** The BR starts as a copy of the net it attacks (the specialist, or for the heuristic comparison the same specialist copy, so both BRs start equal). The frozen seats play greedily (ε = 0), as in evaluation. BR seeds 30, 31, 32: one BR per W1024 confirm net, and one heuristic BR per seed so the pairs line up. The BR budget in samples is set from one dev BR trained to 120M against the M3 W1024 seed-20 net (`4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4`, checkpoint 37500), read where its edge flattens, then pre-registered.
- **Alternatives:** From scratch; frozen seats at the training ε 0.01; a fixed 60M budget with no curve; a budget equal to L.
- **Rationale:** Starting from the specialist skips relearning the game, so the same budget gives a tighter lower bound. Greedy frozen seats attack the policy that is evaluated. BR seeds are not specialist training seeds, so rule 2 is untouched.
- **Reference:** Timbers et al. 2022 (silent on start, opponent sampling and budget); judgment call.
- **Revisit if:** the dev curve shows the warm-started BR stuck near 0 while a from-scratch probe climbs.

## 2026-12-01 — M7: the sidecar gets plays as cards only; Python re-derives each pattern
- **Decision:** Node sends every play (table, history, legal actions) as its wire form, sorted card ids or `"pass"` (`web/PROTOCOL.md`), never the JS pattern object. The adapter rebuilds each `Play` with Python's own `classify(cards, num_decks, leading=True)`.
- **Alternatives:** Send the JS `pattern` object and convert it field by field.
- **Rationale:** One pattern implementation feeds the encoder: the one the net was trained on, so no second translation can drift. `leading=True` is safe: it only adds the 6-7 case, and a 6-7 is only ever legal (played or offered) as a lead; every other play classifies the same either way.
- **Reference:** None — judgment call.
- **Revisit if:** the rules change what `leading` allows beyond 6-7.

## 2026-12-02 — Finding: M4 long run (W1024 Adam 3e-4, seed 20, 300M)
- **Decision:** Finding, dev only, one seed, no claim. The final config trained to 300M samples (93,750 updates) in 11.3 learner hours (11.4 h wall). Scored at every 2nd checkpoint on the 1,000 dev deals (seed 22), 95% CI over deals. At 120M / 240M / 300M: heuristic +0.181 / +0.234 / +0.253; greedy +0.852 / +0.875 / +0.907; styles table +0.332 / +0.374 / +0.399; nets table −0.005 / +0.060 / +0.065. Heuristic and styles still rise slowly at 300M (about +0.03 per 100M); nets is flat from about 240M; greedy is flat from about 40M. Checkpoint-to-checkpoint noise is about ±0.02.
- **Rationale:** Caveat: the nets-table opponents include a 300M net, so a flat nets curve may mean those opponents are matched, not that learning stopped. The first eval crashed on a 255-byte file-name limit; all checkpoints were re-scored at `c8c2b02`.
- **Reference:** `results/specialist/runs/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4/` (`*_ckpt0-93750_n39_3c86dcb9*`), produced by `scripts/evaluate_checkpoints.py` (`scratch/m4_rescore.sh`); training log `runs/specialist/…/log.jsonl` on teapot.
- **Revisit if:** —

## 2026-12-02 — M4: run length L = 300M
- **Decision:** Both confirm arms (W1024 and W512, seeds 0–2) train to L = 300M samples (93,750 updates) and are scored at their final checkpoint.
- **Alternatives:** 240M (most of the nets gain, about 9 teapot hours less); 200M or 160M (15–21 h less, leaves a third to half of the late gain).
- **Rationale:** The confirm runs once, and heuristic and styles, two of the three fields L is read from, still rise at 300M; 300M is the stage plan's cap. It also gives the W1024-vs-W512 comparison the most room to show a 1024 stall. Cost: confirm training about 46 teapot hours (W1024 3.77 h and W512 1.34 h per 100M per seed).
- **Reference:** the 2026-12-02 long-run Finding above.
- **Revisit if:** the confirm budget becomes the binding constraint.

## 2026-12-02 — M5: `belief_search` exploration starts before M4 is done, dev net only
- **Decision:** M5 exploration starts now, beside M4. It uses only the dev net (W1024 Adam 3e-4, seed 20, 300M, checkpoint_093750) and dev deals (seed 22). Confirm runs wait for the 3 M4 confirm specialists and M4's logged outcome.
- **Alternatives:** Wait for M4 to close (plan §5 order).
- **Rationale:** Exploration makes no claims, so its order cannot bias M4. Search code and budgets get ready while M4 trains. Test seeds and sealed deals stay untouched.
- **Reference:** None — judgment call.
- **Revisit if:** M4 fails its ladder, or teapot contention delays M4's confirm.

## 2026-12-02 — M5 `belief_search`: stage 1 tries every legal move; pruning decided from data
- **Decision:** Stage 1 search scores every legal move, with no top-n cut by the net's Q. It logs the Q-rank of the rollout-best move at each decision. The pruning width n is decided from that log before the 16× / 64× runs.
- **Alternatives:** Prune to the net's top n moves from the start (cheaper on leads with 30–300 moves).
- **Rationale:** The moves search must find are the ones the net undervalues. In the 2026-12-02 notebook chaining probe, 2♥ had net Q 0.00 and the best rollout (1.77), so a Q cut would prune the fix. All moves at 1× / 4× is affordable; the log says how wide n must be.
- **Reference:** Lab notebook 2026-12-02 (chaining weakness, `rollout.mjs` table); judgment call otherwise.
- **Revisit if:** the Q-rank log shows the rollout-best move almost always in the net's top few.

## 2026-12-02 — M5 `belief_search`: the forward-cost unit is samples per legal move
- **Decision:** k× (1×, 4×, 16×, 64×) means k sampled hidden deals per legal move. Each sample is rolled out to the end of the hand with the net in every seat, and the move with the best mean points is played. Net calls per decision are logged beside every result.
- **Alternatives:** (B) k × the raw policy's net calls for the rest of the hand; at 1× and 4× that budget cannot roll out every move even once. (C) k × a fixed number of net calls per decision, split across moves; the base number is arbitrary, and many-move turns get thin samples.
- **Rationale:** H1 asks whether more samples help; trials per candidate is the knob rollout search turns. Even 1× costs about 100–200× the raw net's compute (about 8 moves × about 20 net calls per rollout), so the plan's "forward cost" is read as a relative ladder, not as matched compute. The net-call log keeps a compute-matched comparison possible.
- **Reference:** Tesauro & Galperin 1996, NIPS 9 (peer-reviewed), §2, p. 1070: "Thus in order to resolve the best play by Monte-Carlo sampling, one would need on the order of 10K or more trials per candidate, or a total of hundreds of thousands of Monte-Carlo trials to make one move decision." Limit: perfect-information backgammon with about .01-equity gaps between candidates; the trial count does not transfer as a number. Long et al. 2010 does not vary or report sample counts, so it does not back this choice. Shelved: ~/os/knowledge/library/big-two-ai/tesauro-1996-online-policy-improvement-rollouts.md.
- **Revisit if:** the confirm needs a compute-matched comparison against a bigger net, or per-decision cost varies too much to budget.

## 2026-12-02 — M4 stage 2: BR gate rules and two spec gaps
- **Decision:** (1) Gate 3 passes if the BR's first loss, over 2,048 samples, is within 2× of θ₀'s mean over its last 10 logged updates. (2) Gate 6 checks the frozen net in one process: weights bit-identical before and after 100 hands. (3) The dev BR run uses seed 33. (4) `train()` refuses `start_checkpoint` without `fixed_policy`.
- **Alternatives:** (1) a tighter tolerance at 256 samples; (2) reading weights back out of an actor process; (3) seed 30; (4) allow warm-started self-play.
- **Rationale:** The spec gave gate 3 no number, and a 256-sample loss swings about 2×. Each actor loads its own frozen copy from disk, so the in-process check is the one a test can run. Seeds 30–32 belong to the confirm BRs. Warm-started self-play has no use, so a start without a frozen policy is a forgotten flag. All four came from the 2026-12-02 independent `/ml-engineer` audit (verdict PASS; gates 3 and 6 run informally and passed).
- **Reference:** None — judgment call.
- **Revisit if:** gate 3 fails on a run that is otherwise healthy, or a warm-started self-play run is wanted.

## 2026-12-02 — M4 stage 2: the BR known-answer check plays greedy, not random
- **Decision:** The known-answer check trains a BR of the M3 W1024 seed-20 net (checkpoint 37500) against 3 `greedy_agent` seats, to 3M samples on teapot (24 actors, GPU learner; seed 33). It passes if the final checkpoint's paired per-deal difference against the M3 net, both scored vs greedy on the dev deals (seed 22, 1,000), has a 95% bootstrap CI above 0. The 1M and 2M checkpoints show the trend only.
- **Alternatives:** `random_agent` (the stage plan's first choice); `heuristic_agent`.
- **Rationale:** Against random, M3 already scores +1.102 (95% CI +1.089 to +1.115) of a possible +1.25. Some deals can't be won by any play, so the real room is smaller and unknown, and a small gain can't tell broken code from no room. Random also has no repeatable habits, so a BR against it mostly learns to play well, which M3 already does. Greedy plays a given position the same way every time, so a BR has habits to punish; M3 scores +0.90 against it (room 0.35). Heuristic is ruled out: it is slow in 3 of 4 seats, and a BR against it is one of the real runs, whose answer is not known in advance.
- **Reference:** M3 vs random, `results/specialist_explore/runs/4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4/…_eval_dev_n1000_seed22_ckpt37500.*` (`scripts/evaluate_checkpoints.py`); laptop probe 980 samples/s (`runs/specialist/probe_br_random_laptop/`). Judgment call otherwise.
- **Revisit if:** the greedy BR shows no gain at 3M; then a longer run on teapot, not a different opponent.

## 2026-12-02 — Finding: M4 stage 2 BR known-answer check passes
- **Finding:** A BR of the M3 W1024 seed-20 net (ckpt 37500), trained against 3 `greedy_agent` seats for 3M samples (teapot, 24 actors, seed 33, 125e5a0), beats that net's own edge vs greedy. Final checkpoint 938: paired per-deal gap **+0.151, 95% CI [+0.133, +0.169]** over 1,000 dev deals (seed 22); pass rule (CI above 0) met. Edge vs greedy: M3 +0.900, BR +1.030 / +1.052 / +1.051 at 1M / 2M / 3M samples (trend only). Loss 0.62 → 0.14.
- **Meaning:** the BR pipeline learns to exploit a fixed opponent with known habits; the known-answer step of stage 2 is closed. The gain flattens after about 1M samples, at about 0.15 of the 0.35 room: most of the rest is probably unwinnable deals. Input to sizing the dev BR to 120M.
- **Reference:** `results/specialist/checks/br_known_answer.json` (`scripts/br_known_answer.py`); BR scores in `results/specialist/runs/4p1d_dmc_teapot_a24_u938_seed33_br-greedy_from-explore-w1024-seed20/`; M3 baseline `results/specialist_explore/runs/4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4/…_ckpt37500_deals.csv`; launch script `scratch/br_known_answer.sh`. Exploration only (dev deals, dev seed).

## 2026-12-02 — Finding: private frozen-net copies halved the BR's actor rate; sharing one copy fixes it
- **Finding:** The BR budget probe (piece 3; teapot, 24 actors, GPU 0, seed 33, 120 s, BR vs 3 frozen M3 W1024 seed-20 nets) ran at a median **798 samples/s** (updates 6+; actors' wait 3.89 s, learner 0.12 s per update). Each actor loaded its own copy of the frozen net (26.5 MB). After `a3506fd` loads it once in `train()` and puts it in shared memory, the same probe runs at **1,543 samples/s** (×1.93; wait 1.99 s, learner 0.08 s). One run each on an idle box (load 0.4); repeated below.
- **Meaning:** The same cache contention as the 2026-11-12 Finding: teapot's cores share 32 MB of L3 in groups of six, and six private 26.5 MB copies do not fit, so every frozen-seat move reads weights from main memory. Self-play already shared its net; the BR's frozen seats did not. The fix is a pipeline change: full suite 670 passed, 3 skipped; gate 6 still passes and now also checks the frozen weights are in shared memory (fails with the `share_memory()` line removed). The rate is still about 25% below the rough ceiling of self-play ÷ 4 (about 2,100/s); the cause of that gap is untested. Dev BR at 120M: about 22 h (was about 42 h).
- **Reference:** `results/specialist/checks/br_shared_net_probes_{teapot,laptop}.json` (`scripts/summarize_probe_logs.py`, medians after 5 start-up updates); logs `runs/specialist/probe_br_m3/log.jsonl` (125e5a0) and `runs/specialist/probe_br_m3_shared/log.jsonl` (a3506fd), copied from teapot `stacker-bot-br`; launch scripts `scratch/br_budget_probe.sh`, `scratch/br_shared_probe.sh`. Cause sourced from the 2026-11-12 Finding (pinned and alternated tests there), not re-measured here.
- **Confirm probes (same day, same settings unless noted, `scratch/br_confirm_probes.sh`):**
  - Alternated private / shared, 3 each, 24 actors: **833 · 835 · 836** against **1,535 · 1,584 · 1,597** samples/s. ×1.89 on the medians; the ranges do not overlap. The first single pair is reproduced.
  - 6 actors pinned to one L3 group (cores 0–5, no SMT siblings): 405 private, 606 shared (×1.50). With the cause in one cache group, sharing still wins, as on 2026-11-12.
  - 36 actors, shared: 1,568, the same as 24. More actors do not help here either (as in M3 self-play, 2026-11-17).
  - Laptop, 4 actors, CPU learner, alternated 2 each: 216 · 199 private, 197 · 206 shared: no effect. Inference, not tested: the laptop's cache is smaller than one 26.5 MB net, so even one shared copy misses it. Each laptop run had only 1–2 updates past start-up.
  - Not explained: per actor, the 6 pinned shared actors make 101 samples/s and the 24 unpinned make 65. Untested candidates: two actors on one core's SMT pair; memory bandwidth across four groups.
- **Revisit if:** the 20M dev BR's logged rate falls well below about 1,500 samples/s.

## 2026-12-02 — M4 stage 2: the dev BR runs to 20M samples, not 120M
- **Decision:** Stage 2 piece 4 trains the dev BR (vs the M3 W1024 seed-20 net, ckpt 37500; seed 33) to 20M samples, scored by checkpoint vs the M3 net field. It is extended only if its edge is still rising at 20M.
- **Alternatives:** 120M as the stage plan said (about 22 h at the probe rate); a shorter run (5M).
- **Rationale:** At 1,543 samples/s, 20M is about 3.6 h and 120M about 22 h. The known-answer BR vs greedy flattened by 1M samples (+1.030 / +1.052 / +1.051 at 1M / 2M / 3M), so 20M is 20× past where that curve flattened. A frozen net has more habits than greedy, so it may flatten later; 5M would risk stopping too early. The BR budget for the 6 confirm BRs is pre-registered from where this curve flattens, as the stage plan already says.
- **Reference:** Finding above (rate); `results/specialist/checks/br_known_answer.json` (flattening). Judgment call otherwise.
- **Revisit if:** the edge is still rising at 20M: extend from the last checkpoint.

## 2026-12-03 — Finding: M4 stage 2 dev BR vs the M3 net, 20M samples
- **Finding:** A BR of the M3 W1024 seed-20 net (ckpt 37500), started from that net and trained against 3 frozen copies of it playing at ε = 0, to 20M samples (6,250 updates; teapot GPU 1, 24 actors, seed 33, `a3506fd`; 10:40–14:35 PST, 1,432 samples/s). Each 2M checkpoint scored 1v3, paired per deal against the M3 net's own score from the same seat, on the 1,000 dev deals (seed 22), 95% bootstrap CI. Edge at 0 / 2 / 4 / 6 / 8 / 10 / 12 / 14 / 16 / 18 / 20M: +0.0000, +0.0018, +0.0085, +0.0025, +0.0132, **+0.0267**, +0.0035, +0.0015, **+0.0222**, **+0.0220**, +0.0055 (bold: CI above 0). Each CI is about ±0.016.
- **Meaning:** The edge rises by about 8M (mean +0.004 over 2–6M, +0.0135 over 8–20M; means of the logged points, read by hand) and does not grow after that; the later points swing between 0 and +0.027 inside the noise. The M3 net gives this BR about a tenth of the edge a BR gets against greedy (+0.151, Finding above). A BR is a lower bound (Timbers 2022 §3): a stronger attacker could find more. Checkpoint 0 = 0 exactly is the paired-scoring sanity check. The rate (1,432/s) meets the shared-net Finding's revisit line.
- **Reference:** `results/specialist/runs/4p1d_dmc_teapot_a24_u6250_seed33_br/` (one `…_ckpt<N>.{csv,json}` and `_deals.csv` per checkpoint, `scripts/evaluate_checkpoints.py --field-run 4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4 --field-checkpoint 37500 --deals 1000 --seed 22`); launch and score scripts `scratch/br_dev_20m_queued.sh`, `scratch/br_dev_20m_score.sh`; training log `runs/specialist/4p1d_dmc_teapot_a24_u6250_seed33_br/log.jsonl`. Exploration only (dev deals, dev seed). Figure: Exploration Arms Review, tab 7.

## 2026-12-03 — M4 stage 2: the BR budget is 20M samples
- **Decision:** Every confirm BR (3 specialist BRs and 3 heuristic BRs, seeds 30–32) trains to 20M samples (6,250 updates at 24 actors) and is scored at its final checkpoint.
- **Alternatives:** 10M (half the cost; sits at the start of the plateau, so a confirm BR could under-train); a longer dev BR first, for example 40M (about 8 h; only useful if the late points are a slow climb, which the curve does not show).
- **Rationale:** The dev curve stops rising by about 8–10M, so 20M is about 2× past it and covers every point seen. The stage plan extends the dev BR only if it is still rising at 20M; it is not. The rung-4 revisit line ("the dev BR curve has not flattened by its budget") is not hit. Known gap, settled 2026-12-01: the budget comes from one curve, one seed, one net; the heuristic BR may flatten at a different point.
- **Reference:** the 2026-12-03 dev BR Finding above.
- **Revisit if:** a later dev BR (another net or seed) is still rising at 20M, or teapot hours become the binding constraint.

## 2026-12-03 — Pre-registration: M4 confirm, ladder, width arm and rung 4 on 4p1d
- **Decision:**
  - **Config (both arms):** Adam 3e-4, depth 5, history 15, ε 0.01, MSE head, no chair, no reuse, 24 actors; W1024 (pre-registered config) and W512 (width arm). Training seeds 0, 1, 2. L = 300M samples (93,750 updates); the final checkpoint is scored, no selection.
  - **Deals and metric:** the first N = 1,000 sealed `4p1d` deals for every comparison. Metric: mean per-deal 1v3 difference in points per hand (test seat − field share, over the 4 rotations), 95% percentile-bootstrap CI over deals. Run from a clean commit; each result JSON records `uncommitted_changes: false`.
  - **Ladder (gating, W1024 only):** random → greedy → heuristic, in order. A rung passes if the CI lower bound is > 0 at every seed. The first failing rung ends the ladder: reported, no rescue (rule 3). Report each seed's mean and CI and the mean ± sd of the 3 seed means.
  - **Rung 4 (non-gating, W1024 only; settled 2026-12-01):** per seed s ∈ {0, 1, 2}, a specialist BR and a heuristic BR, BR seeds 30–32, both started from the seed-s W1024 net, trained to 20M samples, scored at their final checkpoint. Per-deal (heuristic BR edge − specialist BR edge) on the same 1,000 deals; passes if the CI lower bound is > 0 at every seed. A fail is a reported limitation.
  - **Width (non-gating):** W1024 − W512, paired per deal and per seed pair (`scripts/width_paired.py`, two-level bootstrap), against the heuristic, styles and nets fields; the nets table seats the M3 seed-20 net (`4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4`, checkpoint 37500) as the fixed opponent net. **Pass:** W1024 does not lose on any of the three, where a loss is a CI upper bound < 0. Headline: the worst field's gap; the mean of the three is secondary; greedy reported, not weighed. Which width is the project's final config afterwards is Nate's judgment call, weighting consistency across the three fields over one large win, logged as a judgment call.
  - **Budget:** about 75 teapot hours (confirm about 41–46 h, BRs about 27 h, eval about 1–2 h), re-probed on teapot (2-minute probe) before launch; overruns logged with real hours.
- **Alternatives:** N sized per comparison (500 for the ladder): saves minutes only. Drop random: reopens frozen rule 3 for minutes. Drop the W512 arm: saves about 12 h, leaves the width choice dev-only. Width tested on the heuristic only, or an all-fields pass: rejected by Nate; the three fields judged together. Mean of the three width gaps as headline: rejected, it ranks one large win with two losses above small consistent gains.
- **Rationale:** Dev σ for the M3 net (seed 20, ckpt 37500, 1,000 dev deals): 0.20 vs random, 0.32 vs greedy, 0.35 vs heuristic; dev BR per-deal σ about 0.27, so rung 4's difference ≈ 0.39 if the two BRs are independent. N = (2.8σ/δ)² at N = 1,000 gives 80% power at δ ≈ 0.03 (ladder) and ≈ 0.034 (rung 4). The W512 arm exists because the width choice was made after seeing the data (2026-12-01 correction). The width pass is a no-loss check: the CI upper bound needs to be < 0 for a loss, so it detects a clearly worse 1024, not equivalence. Exploitability is claimed for W1024 only; nothing is claimed about W512's.
- **Reference:** Architecture plan §3, rules 1–5; decision log 2026-12-01 (width kept, rung 4, BR settings), 2026-12-02 (L = 300M), 2026-12-03 (BR budget 20M); `results/characterization/4p1d_sigma-to-n_heuristic-vs-greedy_dev_n1000_seed12.csv`; Colas et al. 2018, arXiv 1806.08295 (preprint).
- **Revisit if:** never for this run: a pre-registration is fixed once a sealed deal is played.

## 2026-12-03 — M5 `belief_search`: rollout ties go to the net's Q
- **Decision:** When two or more legal moves have the same rollout mean, search plays the one the net scores higher; equal Q falls to the lowest index.
- **Alternatives:** lowest index (the first eval's rule); random among the tied moves.
- **Rationale:** Rollout points are 0, 1 or 2, so at k ≤ 4 many moves tie, often all of them at 0. Lowest index then overrides the net with no evidence: 39% agreement with the net at k=1, −0.48. Rollout policy improvement keeps the base policy's move unless another scores strictly better (Tesauro & Galperin 1996). The tie rule is what makes it improvement over the net.
- **Reference:** commit 335a874; `test_rollout_tie_goes_to_the_net_move`; library `tesauro-1996-online-policy-improvement-rollouts`.
- **Revisit if:** rollout values become continuous (depth-limited leaves score with Q), where ties stop happening.

## 2026-12-03 — Finding: M5 stage 1, PIMC search loses to the dev net at k=1, 4, 16
- **Finding:** Search (seat 0) vs the raw dev net (W1024 Adam 3e-4 seed 20, ckpt 93750), dev deals seed 22, 4 rotations, paired, bootstrap 95% CI. Net-Q tie rule: k=1 −0.12 [−0.14, −0.10] and k=4 −0.17 [−0.18, −0.15] on 1,000 deals; k=16 −0.07 [−0.10, −0.04] on 300. On the same 300 deals: k16 − k4 +0.09 [+0.05, +0.13], k16 − k1 +0.03 [−0.01, +0.08]. Net-move agreement 80.5% / 68.1% / 65.0%. Index tie rule (negative result): k=1 −0.48, k=4 −0.29.
- **Meaning:** rollout noise is a real cause, since more samples made departures better. Bias from uniform guesses or strategy fusion is not ruled out. Stage 2 runs k=64 full width to separate the two. Exploration only, not evidence for H1.
- **Reference:** `results/belief_search/runs/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4/` (335a874, 1074c5a); paired numbers via `scripts/belief_search_paired_compare.py` once built (stage 2 piece 3).

## 2026-12-04 — Clarification: M4 confirm width fields and scoring seed (before any sealed deal)
- **Decision:** Corrects the 2026-12-03 pre-registration's "nets table seats the M3 seed-20 net (Adam, ckpt 37500)". The width fields are the tables as the M3 code defines them. **Nets:** `MIXED_TABLES["nets"]`, three fixed RMSprop M3 nets (`4p1d_dmc_teapot_a24_u37500_seed20_width1024-lr3e-4`, `..._u37500_seed20_lr3e-4`, `..._u93750_seed20`). **Styles:** its net seat is `4p1d_dmc_teapot_a24_u18750_seed20`, ckpt 18750 (`plot_arms.STYLES_NET_RUN`), as in M3. **Scoring seed:** each net is scored with its own training seed's test seed: W1024 seed s, W512 seed s and both BRs of seed s use `--seed s` on the first 1,000 sealed deals, so each width pair and each BR pair plays identical games. Scoring runs through `evaluate_checkpoints.py --confirm` (final checkpoint only, clean commit).
- **Alternatives:** seat the Adam seed-20 net as the pre-registration wrote (no table in the code takes it, and it would make the width fields differ from M3's); one scoring seed for every net (M3 dev practice, but M1's confirm scored per test seed).
- **Rationale:** Written before any sealed deal is played, so it clarifies the pre-registration rather than reopens it. Same tables as M3 keeps the confirm's width test comparable with the dev result that motivated the W512 arm. Per-seed scoring follows M1's confirm (2026-11-07) and keeps pairs on identical games.
- **Reference:** decision log 2026-12-03 (pre-registration), 2026-11-07 (M1 confirm); `scripts/plot_arms.py` (`STYLES_NET_RUN`), `scripts/evaluate_checkpoints.py` (`MIXED_TABLES`).
- **Revisit if:** never for this run.

## 2026-12-05 — Finding: M5 stage 1 addendum, k=4 is reliably worse than k=1
- **Finding:** Paired on dev deals 0–999 (seed 22), dev net, net-Q tie rule: k4 − k1 = −0.046 [−0.069, −0.021]. With the stage 1 Finding: k16 − k4 = +0.088 [+0.045, +0.132], k16 − k1 = +0.034 [−0.009, +0.078] (300 deals).
- **Meaning:** the curve dips before it climbs. k=4 departs from the net more often (agreement 80.5% → 68.1%) without enough samples to tell real gains from lucky ones (winner's curse; inference, not tested), and k=16 recovers the dip. Exploration only.
- **Reference:** `scripts/belief_search_paired_compare.py` (ed2c5c3); `results/belief_search/runs/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4/paired_*` (7a9664f).

## 2026-12-05 — Finding: M5 stage 2, k=64 ties the dev net and the curve still climbs; M5 pauses for the M4 net analysis
- **Finding:** Search (seat 0) vs the raw dev net, dev deals 0–299 (seed 22), 4 rotations, full width, net-Q tie rule: k=64 −0.014 [−0.047, +0.019], net-move agreement 66.5% (top 3: 91.0%, top 8: 99.0%). Paired on the same 300 deals: k64 − k16 +0.058 [+0.020, +0.095]; k64 − k4 +0.146 [+0.101, +0.191]; k64 − k1 +0.092 [+0.047, +0.138]. Cost 85 worker-seconds per deal; peak GPU memory 10.4 GB per worker.
- **Meaning:** rollout noise explains most of search's loss, since each 4× in k still pays (+0.09, then +0.058). Search reaches the net but does not beat it; bias (uniform guesses, strategy fusion) is not ruled out. Raising k further costs about 4× per step for a shrinking gain and is too slow to play with, so the next lever is making each sample worth more. Exploration only, not evidence for H1.
- **Decision (Nate):** M5 pauses here, back to the plan's order. Stage 3 waits for the M4 net analysis, because each candidate leans on what it measures: depth-limited rollouts on how accurate the net's Q is, top-8 pruning on how reliable its ranking is, the uneven sample split and weighted guesses on where the net is weak. Candidates: depth-limited rollouts, top-8 pruning, uneven sample split (successive halving), weighted guesses; chosen after the analysis and a §3a library pass. k=256 only if the analysis shows the curve about to cross 0.
- **Reference:** `results/belief_search/runs/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4/` (a995de3); stage plan `belief_search` stage 2 outcome.
- **Revisit if:** the M4 net analysis is done, or M4's confirm specialists differ enough from the dev net that dev search results stop transferring.

## 2026-12-05 — `specialist_analysis`: a diagnostic stage between M4 and M5
- **Decision:** Add slug `specialist_analysis` ("M4.5"). It looks inside the M4 confirm nets and the dev net (seed 20, W1024): which moves and patterns they prefer, how they use each card, what they get right and wrong, and how good their Q is as a value estimate. Dev deals (seed 22) only; no claims. Its outputs aim a possible ExIt milestone and inform M5 stage 3.
- **Alternatives:** fold the analysis into `belief_search` (it serves ExIt too, not only search); skip it and pick M5 stage 3 blind.
- **Rationale:** M5 paused because each stage-3 candidate depends on something about the net nobody has measured (decision log 2026-12-05). The chaining weakness (notebook 2026-12-02) is one anecdote, and ExIt needs targets backed by data.
- **Revisit if:** a question needs sealed deals; that needs a pre-registration first.

## 2026-12-05 — `specialist_analysis`: site play as a descriptive comparison
- **Decision:** 4p1d human decisions from stackerbot.org, anonymized on the droplet (names and logins dropped, each person a number), are a descriptive comparison for the net's style (N1 pattern types, N2 card timing), beside the heuristic. Forced moves are excluded; probable auto-plays (a seat played for while away) are flagged. Diagnostic only: never evidence, never paired with dev or sealed deals. The copy lives in `data/site-play/`, gitignored.
- **Alternatives:** heuristic only (reproducible and paired on identical deals, but scripted, not how people play); humans only (loses the paired comparison).
- **Rationale:** Nate wants the net compared with how people actually play. Count 2026-12-05: 4p1d 678 hands, 10,086 human decisions (5,143 passes, many forced under pass-lock), 24 people, 2026-12-02 to 12-05; other configs about 1,000 decisions, dropped.
- **Revisit if:** one person dominates the decisions, or auto-plays can't be separated from real moves.

## 2026-12-06 — Finding: M4 confirm passes the ladder and rung 4; width shows no loss and no gain at 300M
- **Finding:** Pre-registered confirm (decision log 2026-12-03, clarified 12-04), first 1,000 sealed `4p1d` deals, final checkpoints (93,750 updates), per-deal 1v3 mean with 95% bootstrap CI over deals, each net scored with its own test seed, clean commits (run `11f64a5`, eval `a116621`).
  - **Ladder (gating, W1024): pass.** Every rung's CI lower bound > 0 at every seed. Mean ± sd of seed means: random +1.112 ± 0.006, greedy +0.865 ± 0.013, heuristic +0.256 ± 0.010 (seeds 0/1/2 vs heuristic: +0.245 [+0.224, +0.267], +0.263 [+0.241, +0.285], +0.261 [+0.240, +0.282]).
  - **Rung 4 (non-gating): pass.** Heuristic BR edge − specialist BR edge: +0.593 [+0.560, +0.627], +0.578 [+0.546, +0.610], +0.551 [+0.519, +0.583]. Heuristic BR edge about +0.56 to +0.58; specialist BR edge −0.016 [−0.032, +0.001], +0.004 [−0.011, +0.020], +0.012 [−0.004, +0.028], every CI covering 0.
  - **Width W1024 − W512 (non-gating): pass (no field loses), no gain.** Two-level bootstrap over seed pairs and deals: heuristic −0.010 [−0.023, +0.003], styles +0.005 [−0.008, +0.017], nets +0.012 [+0.001, +0.023]; worst field (headline) heuristic −0.010; mean of the three +0.002; greedy (reported, not weighed) +0.013 [−0.000, +0.025].
  - **Real hours:** confirm training 41.9 h (W1024 about 10 h each, W512 4.0 h each), BRs 26.6 h, sealed scoring 6.3 h summed over 24 jobs (run in parallel); about 75 teapot hours against the 75 h estimate.
- **Meaning:** The M4 specialist beats all three baselines on held-out seeds and sealed deals, and a 20M-sample best response gains nothing measurable against it while the same BR budget gains about +0.57 against the heuristic. Width: the dev gain that motivated the W512 arm (+0.025 vs heuristic at 120M) does not repeat at 300M; W1024 costs 2.5× the training time of W512 for no clear gain. Which width is the project's final config is Nate's judgment call (pre-registration), still open. Exploitability is claimed for W1024 only, at a 20M BR budget.
- **Reference:** `results/specialist/runs/4p1d_dmc_teapot_a24_u93750_seed{0,1,2}_w{1024,512}/`, `results/specialist/runs/4p1d_dmc_teapot_a24_u6250_seed3{0,1,2}_br-{heuristic,specialist}_of-seed{0,1,2}-w1024/` (per-deal `_deals.csv` and result JSONs); tables in `results/specialist/confirm_summary.json`, produced by `scripts/summarize_confirm_specialist.py` (rerun byte-identical; width bootstrap via `stacker.arms.paired_seed_gaps`). Corrected 2026-12-06 at the M4 review: this line first named a scratch script and `scripts/width_paired.py`, which reads dev inputs only.
- **Revisit if:** never for this run; the final-width judgment call is logged separately.

## 2026-12-06 — Correction: the M4 eval budget missed; the eval probe times every field
- **Decision:** Correction to the 2026-12-03 pre-registration's budget line (eval about 1–2 h). Sealed scoring took 6.3 h summed over 24 jobs. The 2-minute eval probe timed one field only; the heuristic and mixed-table fields (styles, nets) cost more per deal, so the probe undercounted. From the next stage on, the eval probe scores a few deals of every field the run will score and sums the per-field times.
- **Alternatives:** keep the one-field probe and pad its estimate by a fixed factor (a guess, breaks again when the field mix changes); time the full eval (not a probe, defeats the budget rule's 2 minutes).
- **Rationale:** The budget rule asks for an estimate from a probe on the target box; a probe that skips the slow fields is not one. Timing every field keeps the probe at about 2 minutes, since a few deals per field suffice. The miss changed no result: the total, about 75 teapot hours, met the 75 h estimate because training ran under its own.
- **Reference:** decision log 2026-12-06 Finding (real hours), 2026-12-03 pre-registration (budget); M4 review Q2 (Nate, 2026-12-06).
- **Revisit if:** a per-field probe misses by more than 2× again.

## 2026-12-06 — The final M4 config is W1024 (judgment call)
- **Decision (Nate):** W1024 is the project's final `specialist` config and the net carried into `specialist_analysis` and `belief_search`. Judgment call, as the pre-registration left it.
- **Alternatives:** W512, which ties W1024 on every field and trains in 4.0 h instead of about 10 h (2.5× cheaper).
- **Rationale:** W1024 loses on no field (worst field heuristic −0.010 [−0.023, +0.003]) and is the only width with a clear gain anywhere (nets +0.012 [+0.001, +0.023]). Exploitability (rung 4) and the M5 dev results were measured on W1024 nets only, so switching widths would leave the downstream stages on an unaudited net. Training cost is paid once; later stages reuse the checkpoints. Off-consensus note: none; with no decisive difference, the cheaper model is the usual default, and W512 stays the named fallback.
- **Reference:** decision log 2026-12-06 Finding (width rows), `results/specialist/confirm_summary.json`; M4 review Q4.
- **Revisit if:** a later stage retrains the net many times (ExIt), where W512's 2.5× training cost matters.

## 2026-12-06 — Closed: the M3 post-hoc width rule (2026-12-01 Correction)
- **Decision:** The 2026-12-01 Correction (the paired width test was chosen after the data) is closed. The M4 confirm pre-registered the same paired two-level test before any sealed deal and ran it on test seeds 0–2.
- **Alternatives:** keep it open until a second confirm (no question left that a second run would answer).
- **Rationale:** The Correction's risk was a test picked to fit the data. The pre-registered rerun removes that: same method, fixed before the data, held-out seeds. Its result (no field loses, no gain at 300M) is the one that counts; the M3 dev gain did not repeat.
- **Reference:** decision log 2026-12-01 Correction, 2026-12-03 pre-registration, 2026-12-06 Finding; M4 review Q5.
- **Revisit if:** none.

## 2026-12-06 — Scope: LLM work enters as `llm_play` (Claude plays directly) and as an M6 candidate
- **Decision:** Reopen plan §1's "Out of scope: any LLM work" for two items only. (1) New slug `llm_play` ("M4.6"): Claude plays 4p1d as an agent through the standard `agent(observation, actions, rng)` contract (observation and numbered legal actions as text, the chosen index parsed back, greedy on an unparseable reply). It is scored with the paired harness, 1v3 against the heuristic and the M4 specialist. It comes next after `specialist_analysis`, ahead of resuming M5, and does not depend on M5 or M6. It is exploration first (dev deals, seeds ≥ 10, no claims). Any sealed-deal comparison needs its own pre-registration. Each Claude reply is logged, because a seed does not replay it. (2) M6 `generalist` gains a candidate arm: an open-source LLM fine-tuned on the specialist's recorded decisions (decision table) across configs, with the untuned model as its vanilla ablation (rule 6). It is a candidate, not a commitment; arms are picked at the M6 pre-registration.
- **Alternatives:** Keep LLMs out of scope: this drops an easy external reference point. Replace the generalist with LLM fine-tuning: this answers a different question (LLM vs purpose-built RL) and drops plan deliverable #4. Make fine-tuning its own milestone: an LLM reads every config as text, so it is naturally a generalist, and M6 already compares arms against specialist controls.
- **Rationale:** Claude playing directly is a one-function agent on the existing harness, so it costs about one stage. It also gives the writeup and the interview story a reference that is not self-made, which the self-referential rung 4 cannot give. The fine-tuned LLM competes for the same M6 slot as the other generalist candidates and is judged by the same per-config tables.
- **Reference:** None — judgment call. Agent contract: `src/stacker/agents.py`; training data: `stacker.decision_table`.
- **Revisit if:** API cost or latency for the `llm_play` eval N exceeds the budget probe, or the M6 pre-registration drops the LLM arm.

## 2026-12-07 — specialist_analysis decision tables: forced turns get Q; site away seats dropped
- **Decision (Nate):** The `specialist_analysis` tables score every net turn with Q, forced turns (one legal move) included. Site rows drop a seat-hand that looked away (≥ 3 choices, each equal to the server's automatic move), per the 2026-12-05 census rule. Cards left are stored in absolute seat order.
- **Alternatives:** Skip Q on forced turns (Claude's suggestion: smaller table, and `checkpoint_agent` never scores them). Keep away seat-hands and flag them.
- **Rationale:** A forced turn's Q is still the net's value estimate for that position, which stage 3's calibration (N3) needs at every point of the hand. The `forced` column marks these turns, so stage 3 can exclude them or split them out; ranking (A2) uses turns with a choice only. Away seat-hands record the server's moves, not the person's, so they are not human play. Seat order relative to the acting seat can be derived later if needed.
- **Reference:** `src/stacker/decision_table.py`; stage plan `specialist_analysis` Stage 1 Outcome; census `scratch/site_play_census.mjs`.
- **Revisit if:** forced turns distort the N3 reliability plot even when split out.

## 2026-12-07 — specialist_analysis N1: pressure map replaced by per-play situation figures
- **Decision (Nate):** The N1 pressure map is replaced by one figure per play type (`situation_<play>.png`, 7 plays) plus a top-play overview (`situation_top_play.png`). Each play figure shows that play's share of choices by lead/follow × own cards × nearest rival's cards for net W1024, heuristic, site all and site without the top player, plus the paired net − heuristic gap with a 95% CI (grey where the CI covers 0). The overview colours each cell by the most common play (hue) and its share (lightness).
- **Alternatives:** Keep the two-measure pressure map alongside. Draw a net − site gap. One interactive HTML page.
- **Rationale:** The pressure map's two measures (follow pass rate, lead single share) are rows of the pass and single figures, so it adds nothing once every play gets the same view. No net − site gap: the site played different deals, so no paired gap exists (Nate: keep net − heuristic only). Colour scales run per play from 0 to that figure's largest share, so rare plays (bombs, triples) stay visible; colour compares agents within a figure, never across figures. Static PNGs stay reviewable and diffable; the localhost toggle viewer stays in scratch/, untracked, never evidence.
- **Reference:** stage plan `specialist_analysis` stage 2 piece 6; prototypes `scratch/prototype_situation_views.py`.
- **Revisit if:** a reader needs to compare one play's colour across figures (then a shared 0–1 scale).

## 2026-12-07 — llm_play runs in parallel with specialist_analysis
- **Decision (Nate):** `llm_play` starts now, in parallel with `specialist_analysis`. It is built in its own worktree (`~/stacker-bot-llm-play`, branch `llm_play` off `main`). This amends the 2026-12-06 scope entry's order ("next after `specialist_analysis`").
- **Alternatives:** Plan now, build after `specialist_analysis` closes.
- **Rationale:** `llm_play` uses only settled parts: the engine, the harness, the heuristic and the final W1024 net. No `specialist_analysis` result feeds it. A separate worktree keeps the two stages' commits apart.
- **Reference:** None — judgment call (order and scope).
- **Revisit if:** a `specialist_analysis` result changes the opponent net or the harness.

## 2026-12-07 — llm_play backends: Sonnet via the subscription CLI and an open model on teapot, $0
- **Decision (Nate):** `llm_play` spends no money. Claude plays as Sonnet through `claude -p` on Nate's subscription (no tools, a replaced system prompt, a JSON-schema reply). A second arm is an open 7–8B instruct model served by vLLM on a teapot GPU. This open model is also M6's untuned LLM base. Its `llm_play` number is exploration only; M6 re-runs it under its own pre-registration.
- **Alternatives:** The paid Claude API (Opus about $1 per deal per field; rejected on cost). Haiku (rejected: too weak to be an informative reference). An open model on the laptop (8 GB M2: a 4B model only, slow).
- **Rationale:** The subscription CLI gives a Claude arm at $0. The open model gives a free arm and seeds M6's untuned-vs-tuned ablation, so the model is chosen by whether M6 can fine-tune it on one teapot GPU. The CLI's usage windows and per-call start-up cost are unmeasured; piece 4's probe measures them before any estimate.
- **Reference:** None — judgment call (cost and scope). Model choice for the open arm gets its own §3a pass at stage 3.
- **Revisit if:** the usage window makes a pilot take more than about a week, or the CLI cannot give clean single-index replies.

## 2026-12-07 — llm_play prompt: home rules plus raw public state, no derived helpers; format frozen
- **Decision (Nate):** Each `llm_play` prompt holds the home rules (a fixed system prompt) and the raw public state: own hand, the table and who played it, passes, cards left per seat, finish order, the full play history, and the legal moves as a numbered list. No derived helpers (unseen cards, high cards still out, a history summary). The format is frozen once piece 1 is checkpointed. Every `llm_play` result states it, and M6's tuned and untuned LLM arms reuse it.
- **Alternatives:** Add derived helpers (a card count, a history summary): likely stronger play, but the score then measures model plus our scaffold. A summary of history in place of the full history.
- **Rationale:** Prompt state design changes an LLM agent's score apart from the information in it, and the effect varies by task and model (Wong et al. 2026). So the format is part of the measurement and must be fixed and reported. Raw state keeps the score about the model. A summary can raise LLM game play quality (Goodyear et al. 2025), so the raw-state score is a floor, and a helper arm stays a possible later exploration arm.
- **Reference:** Wong, Plaat, Bäck, van Stein, Kononova 2026, arXiv:2602.15858 (preprint): "design choices for representing state are a decisive factor in performance, distinct from the availability of information itself"; "Performance effects are task- and model-dependent." Goodyear, Guo, Johari 2025, arXiv:2506.15624 (preprint): "summarized, rather than complete, natural language representations of past history" give play that "more closely matches game theoretic equilibrium predictions". Library: `wong-2026-state-design-llm-dynamic-reasoning.md`, `goodyear-2025-state-representation-llm-routing-games.md`. No card-game study of this choice found.
- **Revisit if:** the fallback rate (unparseable or illegal replies) exceeds about 10% of non-forced turns, or the pilot shows play near random, which would point at the format rather than the model.

## 2026-12-07 — M6 `generalist` scope: three arms over six configs, report-only, no per-config specialists
- **Decision (Nate):** M6 compares, on all 6 configs: (a) an MLP generalist (the specialist net and recipe, trained on mixed configs); (b) a transformer generalist over per-card tokens; (c) the 4p1d specialist (native on 4p1d, zero-shot elsewhere). The LLM arm of the 2026-12-06 scope entry stays a candidate. The claim is report-only: a per-config table with 95% CIs and no pass rule. No per-config specialists and no named 2-deck control are trained. This reopens plan §5 M6 ("vs … the named 2-deck control") and the §10 open item; Nate amends the plan.
- **Alternatives:** Train one specialist per config as controls (6× the M4 training cost). Keep the named 2-deck control. A pass rule (generalist within X of the specialist).
- **Rationale:** The MLP generalist is the clean baseline: same net, so any gap to the transformer is the encoder. The 4p1d specialist column costs eval only. Without per-config specialists no fair pass threshold exists, so the table reports and does not test.
- **Reference:** None — judgment call (scope and budget). Plan §5 M6, §10.
- **Revisit if:** a reviewer needs a per-config specialist to read a gap (then train the one config in question).

## 2026-12-07 — M6 MLP generalist: scratch vs warm-start arms; M3 recipe carried over as assumptions
- **Decision (Nate):** The MLP generalist has two explore arms: mixed configs from scratch, and warm-started from the dev specialist. Curriculum is deferred. History window 15, reward 2/1/0, ε 0.01 and MSE carry over from M3 as assumptions, not re-tested. The MLP generalist gets no auxiliary heads.
- **Alternatives:** A config curriculum (4p1d first). Re-tune the recipe per config. Give the MLP the same aux heads as transformer process 2.
- **Rationale:** The two arms answer whether 4p1d knowledge helps or traps the generalist. Re-tuning the recipe would multiply runs for an unasked question. Aux heads stay off the baseline so process 2 is tested against a plain encoder.
- **Reference:** None — judgment call. M3 recipe: decision log 2026-11-08 (window 15), 2026-11-12 (MSE, reward 2/1/0/0, loop control).
- **Revisit if:** the scratch arm fails to learn a config at all.

## 2026-12-07 — M6 transformer tokens: per-card tokens with split location, seat, global and CLS tokens
- **Decision (Nate):** Each card copy is one token: E_rank + E_suit + E_copy + E_kind (mine / unseen / played) + E_slot (seat counted from me) + E_table (on the table now). E_slot is shared with the seat tokens. One seat token per player: E_slot[k] + W_seat·[cards left 18, passed, finished, owns table]. One global token: W_glob·[players 6, decks 2, bombs 7, leading 1, table kind 3, group 8, span 13]. One learned CLS token; its output row is h. Card tokens get no position (a set). The Q head is the specialist's 5-layer MLP on [h ; enc(a)].
- **Alternatives:** A flat location table (E_location, 10 rows, separate E_seat). Per-entity tokens (one per hand or seat). Seat facts in the global token as 8 fixed slots. Mean pooling. Deep Sets (shared per-card MLP + sum).
- **Rationale:** Shared E_slot links a card to its player's seat token from step 1, and "played" is learned once across all seats, so rare seats 5–7 learn faster. Seat tokens come and go with the players, so no empty slots in small configs. CLS lets the net learn what to summarize; mean pooling weights every card equally. The same head keeps the encoder the only difference from the MLP. Set encoders (Deep Sets, self-attention) learn faster than an MLP once there is more than one entity, and generalize zero-shot to other entity counts (Zhou 2022, robotics). No card-game source tests per-card multi-seat tokens, so the design is a hypothesis.
- **Reference:** Zhou et al. 2022, arXiv 2203.05960, §4.1: "Once there is more than one entity, however, the Deep Set and Self Attention policies learn faster than the MLP." §4.2: they "generalize well and achieve zero-shot success rates comparable to or exceeding the Oracle in most test environments." Patwa 2026, arXiv 2605.28863, App. B: the own hand is "encoded with masked self-attention, and pooled over valid cards"; public sets go through "small feed-forward encoders" (no attention-vs-MLP ablation). Sudhakar et al. 2025, ICLR, §4: "we pad the token trajectories with zeros" (text input, no card or seat tokens). Searched — no per-card multi-seat or variable-player-count transformer card agent found. Library: `zhou-2022-policy-architectures-compositional-generalization.md`, `patwa-2026-big2-self-play-rl.md`, `sudhakar-2025-generalist-hanabi-agent.md`.
- **Revisit if:** the throughput probe (T10) falls below its rate floor, or the transformer fails to learn under every process.

## 2026-12-07 — M6 transformer history: window 15 vs the whole hand as an explore arm; a pure transcript later
- **Decision (Nate):** Move tokens = W_move·(113) + E_slot[mover] + E_age. Explore compares a 15-move window against the whole hand's moves, same seed and dev deals, graphed. A pure LLM-style transcript (events in order, no card locations) is deferred until the whole-hand result is in.
- **Alternatives:** Window 15 only (M3 found no gain from 96 on 4p1d). No move tokens. A transcript encoder first.
- **Rationale:** This takes up the window-190 arm that the 2026-11-22 entry moved to the generalist milestone. M3 already tested window 96 (a whole 4p1d hand) against 15 with the LSTM: heuristic −0.013 tie, greedy +0.002 tie, nets −0.011 loses, at 1.6× the hours (2026-11-29 Finding, sets 5–9); v1 also tied (prior). So on 4p1d a tie is the likely outcome. Two reasons to rerun it here: 2-deck hands are 2–2.5× longer, and the M3 tie could not separate "the information is useless" from "the LSTM failed to extract it" (2026-11-22 known gap); attention reads every move directly. Heuristic hands run 41 moves on average in 4p1d (p99 61) and 102 in 8p2d (p99 160), so 15 moves drop most of a hand. Early passes are evidence about hands for the rest of the hand. Card locations already carry who played what; move tokens add order. Whole hand costs about 130 tokens in 4p1d and 300 in 8p2d (attention ∝ tokens²). A transcript must learn the bookkeeping that location rows give for free, which costs samples under end-of-hand reward (inference).
- **Reference:** decision log 2026-11-22 (window arms, 190 to the generalist), 2026-11-29 Finding, sets 5–9 (window 96 result); `results/characterization/*_game-shape_heuristic_dev_n1000_seed13.json` (moves per hand). Zha 2021 App. C.1 (15 is a default, never ablated there).
- **Revisit if:** whole hand wins clearly (then test the transcript), or the T10 probe makes whole-hand 8p2d too slow. If whole hand ties on every config, history stays at 15.

## 2026-12-07 — M6 transformer training processes: vanilla, owner aux head, kickstart from the 4p1d specialist
- **Decision (Nate):** Three explore processes. (1) Vanilla DMC (the required baseline). (2) Vanilla + an auxiliary head predicting each unseen card's owner, trained alongside RL: L = MSE + λ·CE, the true deal used only as a label. A "can anyone beat this move" head is added only if the owner head wins its ablation vs (1). (2b, aux heads first then RL) runs only if (2) wins. (3) Kickstart: the frozen 4p1d specialist scores the same moves; L = MSE + β·KL(softmax(Q_T/τ) ‖ softmax(Q_S/τ)), β decays to 0. Deep Sets is out.
- **Alternatives:** Pretrain on heuristic play (imitation or MC-return Q regression), dropped: the net should learn by itself. Kickstart from the MLP generalist (waits for that run; inherits its knowledge). Deep Sets as a cheaper set encoder: Zhou 2022 finds it learns faster than attention and extrapolates better on most tasks, so dropping it is the project's choice (attention is the hypothesis under test; Deep Sets would explain a win, not improve the bot), not that paper's finding.
- **Rationale:** Each process is identical to (1) except one part, so each is its own ablation. Kickstarting decays the teacher's weight so the student can pass it; linear-to-0 schedules beat constant ones, which plateau near the teacher (Schmitt 2018; actor-critic, not Q-learning). For distilling Q-values, KL on softmax(Q/τ) beat MSE (Rusu 2016; supervised Atari distillation, τ tuned there, so τ here needs a probe). The 4p1d specialist exists now and covers the most-played config. Predicting the next player's card counts helped DouDizhu play after a slower start (DouZero+), but as a separate model feeding an input, so a shared-encoder owner head is untested and process 2 tests it.
- **Reference:** Schmitt et al. 2018, arXiv 1803.03835, §5.1.1: "Linear schedules that reduce λk to 0 tend to work better"; §5.1: the student "surpasses the teacher by a margin of +43.4% (56.9 vs. 39.7 DMLab-30 score)" (PBT-tuned weight). Rusu et al. 2016, arXiv 1511.06295, §4.2: "Students trained with a MSE loss performed worse than KL or NLL". Zhao et al. 2022 (DouZero+), arXiv 2204.02558, §IV-A: "we just concatenate the prediction results as well as original state features"; §V-B: "the models perform worse than DouZero at first … and achieve a performance better than DouZero." Zhou 2022 §4.1, §4.2 (Deep Sets). Library: `schmitt-2018-kickstarting-deep-rl.md`, `rusu-2016-policy-distillation.md`, `zhao-2022-douzero-plus-opponent-modeling-coach.md`, `zhou-2022-policy-architectures-compositional-generalization.md`.
- **Revisit if:** (1) fails to learn on any config (then (3) becomes the main path).

## 2026-12-07 — M6 transformer size probe; pre-LN vs GTrXL deferred to build time
- **Decision (Nate):** Explore trains (d128, L2), (d128, L4), (d128, L8), (d256, L4); the curves are graphed and Nate picks. Hypothesis: L4 > L2, L8 adds little, d256 adds little. Hours are plentiful, so effectiveness ranks over cost. Block form (pre-LN vs GTrXL gating) is decided at build, after a deep dive with Nate.
- **Alternatives:** Match the MLP on parameters or compute per decision. Pick one size by intuition. Decide block form now.
- **Rationale:** No card-game transformer size ablation exists, so size is tested, not assumed. A plain transformer fails under RL; pre-LN already beats an LSTM; gating is best (Parisotto 2020), but that was on-policy memory RL, not DMC over a set, so the choice needs its own look.
- **Reference:** Parisotto 2020, `parisotto-2020-gtrxl-stabilizing-transformers.md`. Searched — no card-game transformer size ablation found.
- **Revisit if:** L8 or d256 wins by more than the CI (then extend the grid).

## 2026-12-07 — M6 slug: `generalist_explore` for dev work, `generalist` for confirm
- **Decision (Nate):** Dev work uses the slug `generalist_explore` (`results/generalist_explore/`); the pre-registered confirm uses `generalist`. Manifest slug map updated.
- **Alternatives:** One `generalist` family for both.
- **Rationale:** Separate folders keep dev numbers apart from confirm evidence, as `specialist_explore` / `specialist` did.
- **Reference:** None — judgment call (naming). Manifest slug map.
- **Revisit if:** none.

## 2026-12-07 — M6 transformer batching: mixed-config batches with a padding mask
- **Decision (Nate):** Batches mix configs. Each batch pads to its longest decision; a key mask (True = real token) gives padded rows zero attention weight, and CLS never reads them. Gate test: the output is identical with and without extra padding.
- **Alternatives:** Batches grouped by config (less padding, but each update sees one config and the gradient lurches between configs).
- **Rationale:** Mixed batches give every update all configs, so the gradient is an average over the G1 mix. The padding-invariance test fails if the mask is dropped or misapplied.
- **Reference:** None — judgment call (implementation).
- **Revisit if:** padding waste makes the T10 probe miss its floor.

## 2026-12-07 — M6 transformer optimizer: AdamW, lr sweep at (d128, L4), then the size grid
- **Decision (Nate):** AdamW, grad clip 1.0, 1k-update linear warmup. A dev lr sweep {3e-5, 1e-4, 3e-4} runs first at (d128, L4); the size grid then runs at the chosen lr. Curves are graphed; Nate picks.
- **Alternatives:** The specialist's Adam 3e-4 unchanged. The full size × lr grid (12 runs instead of 6).
- **Rationale:** The specialist lr was tuned for the MLP; the only card-game transformer number is Adam 3e-5 with clip 1.0 (Patwa 2026). A sweep gives the transformer the tuning effort the MLP had (Sivaprasad 2020). Sweeping lr at one size first saves 6 runs; the cost is that size and lr can interact.
- **Reference:** Patwa 2026, arXiv 2605.28863, App. C: "The value-based agents use Adam with learning rate 3 × 10−5" … "Gradients are clipped to norm 1.0." `patwa-2026-big2-self-play-rl.md`. Sivaprasad 2020, `sivaprasad-2020-optimizer-benchmarking-tuning.md`.
- **Revisit if:** the winning size is far from (d128, L4) (then re-sweep lr at that size).

## 2026-12-07 — M6 throughput floor: 1/3 of the MLP actor rate per config
- **Decision (Nate):** Before any transformer run, a 2-minute teapot probe per config measures the actor rate. The floor is 1/3 of the MLP specialist's actor rate on the same config. Below it: drop whole-hand history first, then fall back to per-entity tokens.
- **Alternatives:** No floor (accept any rate). A floor set after the probe (biased by the result).
- **Rationale:** A floor fixed before the probe keeps the fallback honest. 1/3 keeps sample counts within reach given plentiful hours.
- **Reference:** None — judgment call (budget). Budget rule (CLAUDE.md).
- **Revisit if:** hours stop being plentiful.

## 2026-12-07 — M6 config mix: each hand's config drawn with p ∝ 1 / moves per hand
- **Decision (Nate):** Both generalists draw each self-play hand's config with probability proportional to 1 / E[moves per hand]: 3p1d 28%, 4p1d 22%, 5p1d 19%, 6p2d 11.5%, 7p2d 10.5%, 8p2d 9%. The actor logs samples per config; the dev run checks the shares stay near equal.
- **Alternatives:** Uniform over hands (8p2d gets about 3× the samples of 3p1d, so long configs dominate the gradient). A curriculum (deferred, 2026-12-07 MLP generalist entry).
- **Rationale:** Every decision is one sample, so drawing hands inversely to their length gives each config about equal samples. The weights come from heuristic hands; the net's hand lengths may differ, which the per-config sample log shows.
- **Reference:** `results/characterization/*_game-shape_heuristic_dev_n1000_seed13.json` (moves_mean 31.9, 41.0, 47.7, 78.8, 86.3, 101.5). None — judgment call for the weighting rule.
- **Revisit if:** the logged sample shares drift more than about 1.5× from equal, or one config lags the others on its curve.

## 2026-12-07 — M6 run length: read L from one long MLP-generalist run capped at 600M samples
- **Decision (Nate):** One long dev MLP-generalist run, capped at 600M samples before it starts. L is read from its per-config curves (where they stop climbing) and used for all explore arms and the confirm.
- **Alternatives:** Reuse the specialist's 300M (one config's budget for six). Pick L without a curve.
- **Rationale:** The M4 specialist showed no gain past 300M on one config; six configs share the samples, so twice that is the cap. Fixing the cap first keeps the run from extending to chase a curve.
- **Reference:** decision log 2026-12-06 Finding (M4 confirm, no gain at 300M). None — judgment call for the cap.
- **Revisit if:** any config's curve still climbs at 600M.

## 2026-12-07 — M6 warm start and teacher: dev specialist in explore, seed k → seed k in confirm
- **Decision (Nate):** Explore warm-starts the MLP generalist and kickstarts transformer process 3 from the dev net (W1024 Adam 3e-4, seed 20, 300M, checkpoint_093750). Confirm generalist seed k (k = 0, 1, 2) uses M4 confirm specialist seed k for both.
- **Alternatives:** One confirm specialist for all three generalist seeds (the three generalist seeds would share one teacher's luck). A confirm specialist in explore (uses test seeds outside a confirm run; breaks the rules of evidence).
- **Rationale:** Explore touches only dev seeds, as M5 does (2026-12-02). Pairing seeds in confirm keeps the seed-to-seed spread honest: each generalist seed carries its own teacher's variance.
- **Reference:** decision log 2026-12-02 (M5 dev net), plan §3 (rules of evidence).
- **Revisit if:** a confirm specialist seed turns out broken (then that generalist seed falls back to its own scratch run).

## 2026-12-07 — M6 eval: per-config ladder plus paired gaps; heuristic > greedy checked on every config first
- **Decision (Nate):** Each generalist is scored per config 1v(n−1) against random, greedy and heuristic, plus paired gaps on the same deals: transformer − MLP and each generalist − specialist, with 95% bootstrap CI. Before any M6 eval, a check confirms the heuristic beats greedy 1v(n−1) on every config (CI lower bound > 0, dev deals). The eval probe times every config.
- **Alternatives:** Eval on 4p1d only (misses the point of a generalist). Skip the heuristic check (M1 checked 4p1d only, so the ladder is unverified elsewhere).
- **Rationale:** A rung that does not beat the one below it on a config is not a valid rung there. 2-deck heuristic hands are slow (6p2d 1.2 s/hand), so per-config probes follow the 2026-12-06 Correction.
- **Reference:** decision log 2026-12-06 Correction (per-field probe); `results/characterization/*_game-shape_heuristic_*.json` (seconds per hand); `stacker.evaluate.paired_differences`.
- **Revisit if:** the heuristic fails to beat greedy on a config (then that config's top rung is greedy, logged as a Finding).

## 2026-12-07 — M6 teapot hours: no cap; every launch needs a probe estimate and Nate's yes
- **Decision (Nate):** M6 has no hour cap. Each run's training + eval estimate comes from 2-minute probes on teapot, re-estimated before launch, and Nate approves each launch. Teapot is shared with M5 and the `llm_play` open-model arm.
- **Alternatives:** A fixed M6 hour budget.
- **Rationale:** M4 confirm is done, so the main competing load is gone. Per-launch approval keeps the budget rule without a number that would need reopening.
- **Reference:** None — judgment call (budget). Budget rule (CLAUDE.md).
- **Revisit if:** M5 or `llm_play` needs teapot blocks that M6 runs would delay.

## 2026-12-07 — M6 excludes expert iteration
- **Decision (Nate):** ExIt is out of M6. If ExIt is later added to the specialist, the M6 generalist columns are labelled no-ExIt.
- **Alternatives:** Add ExIt to both generalists.
- **Rationale:** ExIt depends on M5 search, which is still exploring. M6's question is the encoder and config transfer, not search.
- **Reference:** None — judgment call (scope).
- **Revisit if:** ExIt becomes part of the final specialist before M6 confirm (then the comparison needs a matching note or arm).

## 2026-12-07 — M6 LLM arm: open until `llm_play` finishes; rules prompt covers all six configs
- **Decision (Nate):** Whether a fine-tuned open LLM joins M6, and which agent's decisions it learns from, is decided after `llm_play` (M4.6) finishes, from its results. M6 explore stages 1–5 do not depend on it. The `llm_play` home-rules system prompt covers all six configs, so M6 can reuse the frozen format unchanged.
- **Alternatives:** An explore stage 6 reserved now. Drop the arm. A 4p1d-only rules prompt (M6 would then need a second format, which the 2026-12-07 prompt entry rules out by freezing one).
- **Rationale:** The untuned model's `llm_play` score shows whether tuning is worth teapot GPU time. The 2026-12-06 entry's training data ("the specialist's recorded decisions across configs") does not exist: the specialist plays 4p1d only. The teacher choice (specialist on 4p1d, MLP generalist, or the best generalist arm) needs both `llm_play` and the M6 explore results.
- **Reference:** None — judgment call (order). Decision log 2026-12-06 (scope), 2026-12-07 (`llm_play` prompt).
- **Revisit if:** `llm_play` closes; the M6 pre-registration then picks or drops the arm.

## 2026-12-07 — `llm_play` reply format: enforced JSON, reasoning field before the move
- **Decision (Nate):** The model replies `{"reasoning": <text>, "move": <int>}`, enforced by the backend (Claude CLI `--json-schema`; vLLM guided decoding, unverified until the stage 3 probe). A reply that fails `parse_reply` plays greedy's move and is flagged; the fallback rate is reported beside every number. Frozen with the prompt for the M6 ablation.
- **Alternatives:** Number-only reply (strictest format). Free text ending in a fixed `MOVE: n` line (format not guaranteed).
- **Rationale:** Answer-only formats lower LLM reasoning, and stricter formats lower it more, so a number-only reply would understate the model. A reasoning field placed first keeps a guaranteed format and lets the model reason; the reasoning is logged for analysis.
- **Reference:** Tam et al. 2024, EMNLP Industry, arXiv:2408.02442 (peer-reviewed): "we observe a significant decline in LLMs reasoning abilities under format restrictions. Furthermore, we find that stricter format constraints generally lead to greater performance degradation in reasoning tasks." Library: `tam-2024-format-restrictions-llm-reasoning.md`. That a reasoning-first field removes the cost rests on 2026 preprints (arXiv:2604.03616, 2606.09410) not read: unverified, checked by the piece 4 probe.
- **Revisit if:** the piece 4 probe shows replies too slow or long for the subscription usage window (then number-only, reported as a handicap).

## 2026-12-07 — `llm_play` fields follow the ladder; specialist opponent is the dev seed-20 net
- **Decision (Nate):** The LLM is scored 1v3 against the ladder's rungs, in this order: heuristic first; if it loses, greedy, then random if needed, to place it; if it beats the heuristic, the specialist. The specialist field is the dev net W1024 Adam 3e-4, seed 20, 300M (`runs/specialist/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4`). Reply logs (`replies.jsonl`) stay tracked in `results/llm_play/`.
- **Alternatives:** Only the heuristic and the specialist (the stage plan's first draft). Every rung for every model. A confirm net (seeds 0–2) as the specialist.
- **Rationale:** Two fields cannot place an LLM that loses to the heuristic; the ladder puts it on the same scale as every other agent. Each field costs about the same calls (the LLM's own turns dominate), so climbing from the heuristic spends calls only where they say something new. The confirm nets are trained on test seeds, which stay out of exploration runs; the seed-20 net is the M6 warm-start net and is on the laptop.
- **Reference:** None — judgment call (scope). Decision log 2026-12-06 (`llm_play` scope).
- **Revisit if:** the stage 2 probe shows a usage cost that fits only one field (then the heuristic alone, reported as such).

## 2026-12-07 — `specialist_analysis` A2/A3 oracle: real-deal playouts, fields self-play and heuristic ×3
- **Decision (Nate):** A2 (ranking reliability) and A3 (systematic errors) judge moves by real-deal playouts: at a net choice, every legal move is played on the real deal from a copy of the state and rng, then every seat plays on from its own observation. Greedy play makes one playout per move exact for that deal. Results are read only as averages over decisions (mean value by net rank; alternative − chosen per situation cell), never as single-decision verdicts or a max over moves. Two opponent fields: self-play (the stage 1 dev-net games) and heuristic ×3 (net in one seat, 4 rotations). Goal: systematic errors to fix for play against people online and the arms.
- **Alternatives:** Belief rollouts (M5 `move_values`). Hindsight verdicts per decision. No oracle (N3 plus `_qrank.csv` and proxies). Exploration-arm nets or W1024 seeds as a field.
- **Rationale:** The real hidden hands are one draw from what the net could not see given what it saw (including how opponents actually played), so averages are unbiased for value against that field; nothing in the playout is clairvoyant. Belief rollouts cannot judge the net: M5 search built on them does not beat it (k=64 ties, k=4 loses). An error found in both fields is more likely a general flaw, so more likely to cost points against people, whose continuations cannot be played out.
- **Reference:** Long et al. 2010 (common random numbers across moves, as in M5; `long-2010-pimc-success.md`). Decision log 2026-12-05 (M5 stage 1 addendum).
- **Revisit if:** the averages are too noisy to clear 0 in any cell (add AIVAT control variates, `burch-2017-aivat-variance-reduction.md`), or errors found here do not move results against the arms.

## 2026-12-07 — `llm_play` stage 3: Qwen3-8B untuned, thinking off, bf16 on one teapot 4090; it gates the M6 LLM arm
- **Decision (Nate):** The open model is Qwen3-8B (Apache 2.0), untuned, served by vLLM in bf16 on one teapot RTX 4090 with `--gpu-memory-utilization 0.85`; the other GPU is left free. Thinking mode off: the frozen prompt's reasoning field is the model's only reasoning. It plays the same dev deals and ladder as Sonnet (decision log 2026-12-07, fields). Role: a baseline beside Sonnet and the specialist, and the gate for the M6 LLM arm. If it shows promise, a fine-tuning arm is considered for M6; if not, the arm is skipped and the reason logged. The promise criterion is named with Nate before the stage 3 runs. Named 2026-12-07, before the runs: promise = beats random on dev deals with a 95% CI that excludes 0, and a fallback rate below 5%.
- **Alternatives:** Llama 3.1 8B Instruct (weaker on reasoning boards). Qwen3.5 9B (unchecked, outside 7–8B). Thinking on (closer to Sonnet's private thinking; 3–9 h per field instead of about 25 min). FP8 at the plan's 0.5 memory cap (bf16 8B weights need about 16 GB of 24, so 0.5 does not fit; FP8 is not the exact base M6 would tune).
- **Rationale:** Qwen3 small models are the standard open 8B choice and fine-tune with LoRA on one 24 GB card. Thinking off keeps the format identical to the one M6 would tune on and costs minutes. Expected result: legal but weak play. Fine-tuning on specialist decisions is expected to land at or below the specialist (imitation ceiling; about 20k decisions affordable vs the specialist's 300M), so the arm's case rests on cross-config transfer through rules-as-text, which this baseline helps size.
- **Reference:** BotzoneBench (arXiv 2602.13214, preprint): "even small llm can follow rules, strategic gameplay depends heavily on model capacity." Library: `botzonebench-2026-llm-game-ai-anchors.md`. Qwen vLLM docs (thinking switch, reasoning parser). Imitation ceiling: standard practice, not sourced here; sourced if the arm is proposed.
- **Revisit if:** Qwen3-8B plays at random level with thinking off (then one small thinking-on probe, logged); teapot GPUs are busy at run time.

## 2026-12-07 — Review point: after `specialist_analysis` and `llm_play`, Nate and Claude review the results together before choosing what comes next
- **Decision (Nate):** When M4.5 `specialist_analysis` and M4.6 `llm_play` have both recorded their outcomes, nothing new starts until a joint review session. The review reads both outcomes and decides the next milestone(s), which gets its own decision-log entry and stage plan. M5 stage 3, M6 `generalist_explore` (its stage plan stays a draft), the M6 LLM arm, and any LLM tuning study (`llm_tune`, not yet in the slug map) all wait for it. Stages already under way inside `specialist_analysis` and `llm_play` finish as planned. Nate's three aims are weighed at the review, unranked: (1) a stronger specialist, (2) a generalist that is also superhuman, (3) skills that count for an ML job at a startup.
- **Alternatives:** Go straight to M6 explore per its 2026-12-07 stage plan. Decide the LLM arm and `llm_tune` now, before seeing `llm_play` results.
- **Rationale:** Both stages produce what the next choices depend on: `specialist_analysis` names the specialist's systematic errors and ExIt targets (aim 1); `llm_play` places Claude and untuned Qwen3-8B on the ladder, which gates any LLM tuning (aim 3) and the LLM arm (aim 2). Choosing before they finish commits teapot weeks on guesses. Inputs on the table for the review (2026-12-07 discussion, none decided): ExIt and fixes from A2/A3 errors; M5 search stage 3; the M6 transformer vs MLP generalist; a 4p1d `llm_tune` study (untuned vs SFT vs SFT→GRPO with a per-decision playout reward) with zero-shot eval on the other five configs, hypothesis: an LLM transfers better than the specialist net on 2-deck configs, where the rules change; Claude's estimate that a fine-tuned 8B LLM is unlikely to beat the RL nets as the generalist (about 1,000× fewer samples, teacher ceiling, no ONNX deploy). Open for the review: "superhuman" needs a measurement against people, and human-play evaluation is out of scope in plan §1 (site play is a software add-on, never evidence), so aim 2 needs that line reopened or a proxy named.
- **Reference:** None — judgment call (order). Decision log 2026-12-05 (`specialist_analysis` scope), 2026-12-06 (LLM scope), 2026-12-07 (M6 entries, M6 LLM arm, `llm_play` stage 3).
- **Revisit if:** one of the two stages stalls for long enough that teapot sits idle (then the review can run on the finished one, logged).

## 2026-12-07 — Long-term order: improve the specialist first, then choose the generalist approach; aims ranked
- **Decision (Nate):** Order: (1) M4.5 `specialist_analysis` (stage 4 included) and M4.6 `llm_play` finish in parallel as planned; (2) the review point (entry above) reads both and picks Phase A; (3) Phase A, improve the specialist: candidates ExIt from the A3 and N4 targets and M5 stage 3 search variants; the winner goes on stackerbot.org; (4) generalist decision point after Phase A, between (i) the RL generalist (M6 as in the 2026-12-07 M6 entries, MLP and transformer), (ii) `llm_tune` (a): an open-weight LLM fine-tuned as the generalist, (iii) `llm_tune` (b): an LLM fine-tuned on 4p1d, compared zero-shot on the other five configs against the 4p1d specialist net reconfigured but not retrained, or a mix; the teacher is the improved specialist; (5) M8 writeup. M7 stackerbot.org runs throughout. Aims, amending the review-point entry: ML-job skills (aim 3) rank first; Nate sees an LLM fine-tune as serving aims 3 and 2 together. Aim 2 is restated: not "superhuman", but the best bot on stackerbot.org, a product goal and never evidence. Plan §1's human-play exclusion stands.
- **Alternatives:** The generalist before specialist improvement. M6 RL as the default generalist with the LLM as an arm (the earlier M6 LLM-arm entry). Keeping the aims unranked until the review.
- **Rationale:** The generalist (RL warm-start or LLM teacher) builds on the specialist, so a stronger specialist first lifts every generalist option. Fine-tuning an open-weight model is the ML-job skill Nate weighs most, so the LLM path becomes a full option at the decision point, not only an M6 arm. "Superhuman" had no measure inside the rules of evidence; the site leaderboard gives a product goal without reopening §1.
- **Reference:** None — judgment call (order, aims). Decision log 2026-12-06 (LLM scope), 2026-12-07 (M6 entries, M6 LLM arm, review point).
- **Revisit if:** Phase A finds no gain over the confirm specialist (then the decision point may come straight after the review, logged); `llm_play` shows the open model cannot learn the rules from text.

## 2026-12-07 — Finding: A3 finds no systematic error cell on dev deals (negative result); replication dropped
- **Decision (Nate):** Recorded on dev deals seed 22 (self field 1,000 deals, 28,013 choices; heuristic field 500 deals × 4 rotations, 14,340 choices): of 223 A3 cells, 163 hold ≥ 20 deals (MIN_CELL_DEALS) and 1 is flagged (95% deal-bootstrap CI above 0), against about 8 expected by chance at 95%. The flagged cell is heuristic field, follow, bomb played where pass scored +0.32 [+0.05, +0.58] more (42 deals, 0.007 points per game); in the self field the same cell is +0.07 to +0.13 and not flagged. No cell is called systematic. Piece 5c (seed 23 replication) is dropped, and the bomb-instead-of-pass follow goes to stage 4 as a concept probe. A2 alongside: the gap to the chosen move falls with the net's rank in both fields (rank 2 −0.15, 9+ −0.51 self / −0.39 heuristic), every CI below 0.
- **Alternatives:** A heuristic-field replication on seed 23 (300 deals, about 1 h 55 min laptop) for the one cell: it would hold about 25 deals there, so its CI would stay wide. The planned self-field seed 23 run: cannot recheck a heuristic-only cell.
- **Rationale:** One flag among 163 tests is fewer than chance alone gives, so there is no pattern to replicate. MIN_CELL_DEALS = 20 (approved earlier in stage 3) keeps one-deal cells, whose bootstrap CI has zero width, from flagging. Per-cell averages can still hide errors that are rare inside common cells; stage 4 probes target named concepts directly.
- **Reference:** results/specialist_analysis/error_cells.{csv,png}, error_cells_ranked.csv, rank_value.{csv,png}, from scripts/plot_value_profiles.py (uncommitted at run time); runs/specialist_analysis/playouts_{self_dev_n1000,heuristic_dev_n500}_seed22.json (self-checks 100%).
- **Revisit if:** stage 4 finds the net wrong on a concept whose situations these cells cover (then the cell averages were too coarse, logged).

## 2026-12-08 — Finding: `llm_play` ladder places, Sonnet and untuned Qwen3-8B; stage closed, no decision taken
- **Decision (Nate):** Recorded only; `llm_play` stages 1–3 are closed. Every choice they feed (the M6 LLM arm, any `llm_tune` study, the stage 4 live site) waits for the joint review after `specialist_analysis` (decision log 2026-12-07, "Review point"). Results, 144 dev deals each, seed 10, 1v3 paired duplicate deals, per-deal mean minus the 0.75 field share, 95% deal-bootstrap CI, clean commits:

  | Field | Sonnet (`claude -p`) | Qwen3-8B untuned, thinking off |
  |---|---|---|
  | random | +0.922 [+0.873, +0.969] | +0.655 [+0.601, +0.710] |
  | greedy | +0.561 [+0.498, +0.620] | −0.193 [−0.245, −0.139] |
  | heuristic | −0.002 [−0.061, +0.057] | −0.538 [−0.576, −0.498] |
  | specialist (dev seed-20 W1024, 93,750 updates) | −0.267 [−0.318, −0.215] | not run |
  | fallback rate | 0 / 16,945 calls | 5 / about 13,000 (3 hit the 1,024-token cap, 2 out-of-range moves) |

  Ladder order: specialist > Sonnet ≈ heuristic > greedy > Qwen3-8B > random. Qwen3-8B meets the stage 3 promise criterion (beats random, CI excludes 0; fallback < 0.1%) but places below greedy.
- **Alternatives:** Decide the M6 Qwen fine-tuning arm now (skip, keep, or defer to the M6 plan); Nate deferred it to the review.
- **Rationale:** Exploration on dev deals, not evidence: no sealed deals, no pre-registration; any sealed comparison needs its own. Points for the review, none decided: the promise criterion is met by the letter, yet Qwen3-8B sits below a one-line rule bot; Sonnet, far stronger, still loses to the specialist by 0.27, and an imitation-tuned 8B model is capped by its teacher. The format works for both models (fallbacks near zero), so the gaps are play, not parsing.
- **Reference:** results/llm_play/runs/4p1d_{claude,qwen}-vs-*_dev_seed10/ (replies.jsonl, deals.csv, summary.json), from scripts/evaluate_llm.py. Commits: Sonnet runs d6c6618 (code), results 5c6c4fa, 23639ee; Qwen runs 2075114 (code), results 0f09b4d. The paired Sonnet − Qwen gap (+0.54 vs heuristic, scratch) is not recorded: it has no committed script yet.
- **Revisit if:** a prompt-format change or a different serving setup (thinking on, a larger open model) is proposed for the review; these numbers then become the baseline for it, logged.


## 2026-12-08 — Finding: A3 rebuilt with a stricter flag rule; still no systematic error cell (supersedes the rule in the 2026-12-07 A3 Finding)
- **Decision (Nate):** A3 is now `scripts/build_error_cells.py` (the old version in `plot_value_profiles.py` is removed). Cells: lead/follow × own cards × nearest rival × the chosen pattern. Gaps: runner-up (rank 2 − rank 1) and the pass swap; after a pass the swap compares against the net's own top non-pass move. A cell is an error only if its 95% deal-bootstrap CI is above 0 in **both** fields with ≥ 100 decisions in each; one field only gets "one field". Dev seed 22: 89 self cells and 54 heuristic cells qualify; 0 are flagged in either field. Closest: vs heuristics, follow, 9–13 own cards, rival on 4–8, net passed: +0.044 [−0.025, +0.111]. A2 rebuilt (`build_rank_value.py`), same result: rank 2 −0.154 / −0.150, 9+ −0.512 / −0.392.
- **Alternatives:** Keep the 2026-12-07 rule (≥ 20 deals, one field flags).
- **Rationale:** About 190 cells per field are tested, so a one-field flag at 95% is expected by chance alone. Two fields (different deals and opponents) both clearing 0 is unlikely by chance. The net's own next choice avoids the luck-inflated best-in-hindsight move (as in H3). Limit: thin cells (< 100 decisions) are not read, so rare situations stay untested.
- **Reference:** results/specialist_analysis/error_cells.{csv,png,json}, rank_value.{csv,png,json}, commit a4908da.
- **Revisit if:** a rare-situation or multi-move test finds errors inside cells this rule passed.

## 2026-12-08 — Finding: against bots the specialist is near its measurable ceiling; the remaining weaknesses need multi-move and rare-situation tests
- **Decision (Nate):** Recorded on dev deals seed 22. H1 (1 seat vs 3 dev nets): search k=64 −0.014 [−0.047, +0.019], BR proxy +0.014 [+0.002, +0.027], heuristic −0.26. H2: vs 3 heuristics the net scores about 1.00 per hand (fair share 0.75). H3: hindsight headroom is luck-inflated (per-hand sum above 2), a negative result, not read as room left. A2/A3: the ranking holds; no error cells. Stage 4 is rescoped to test the two weaknesses Nate sees, which the one-move, ≥ 100-decision checks cannot see: planning across moves (an endgame two-move swap) and rare situations (R1 pooled thin cells, R2 calibration by rarity). Concept probes only for what those find.
- **Alternatives:** Stage 4 as outlined (hand-built concept probes scored by rollouts, which cannot overrule the net since search does not beat it). Close stage 4 and go to the review.
- **Rationale:** Every general search came back empty, and each was blind by design to multi-move plans and rare states. Both blind spots can be tested with the existing playout machinery at laptop cost.
- **Reference:** results/specialist_analysis/skill_ladder*, hand_agency*, headroom*, error_cells*, rank_value*; commits 27b36fb, ead67e7, d383e66, a4908da.
- **Revisit if:** R1, R2 and the two-move swap all come back empty (then stage 4 closes and the review follows).

## 2026-12-08 — Match-aware play joins the levers weighed at the review
- **Decision (Nate):** Match-aware play (inputs for the match state, a reward that follows the match, not the single hand) is added to the levers already listed (fewest-plays input, rival-hand aux head, longer training). All four are weighed together in the review after `specialist_analysis` ends, before the next part of the app is built. Nothing is built for it now.
- **Alternatives:** Build a match-aware check inside stage 4; drop it.
- **Rationale:** It changes the reward and inputs, so it is a training change, not a diagnostic. It belongs with the other training levers, chosen once the analysis is in.
- **Reference:** not triggered (scope and order call); docs/stage-plans/specialist_analysis.md, "After the weakness probes (2026-12-08): levers to weigh".
- **Revisit if:** the analysis finds a weakness that only match state explains.

## 2026-12-08 — Missed sure wins replaces the two-move swap test
- **Decision (Nate):** The stage 4 multi-move test is now missed sure wins: when the net leads with ≤ 6 cards and its hand splits into plays where every play before the last cannot be beaten (`cannot_be_beaten`: all unseen cards pooled into one rival hand, no legal answer), not going out first is an error. Pass rule: the miss-rate 95% deal-bootstrap CI is above 0 in all three fields (self, heuristic, styles). Dev deals seed 22 only.
- **Alternatives:** The endgame two-move swap (play two moves in the other order, compare playouts).
- **Rationale:** The swap is read through playouts on one hidden deal, so a gap mixes skill and luck and has no known right answer. A sure win is right by rule whatever the rivals hold. Pooling the unseen cards is conservative: it can miss sure wins, never invent one, so every counted miss is a real error.
- **Reference:** not triggered (diagnostic built on the engine's own rules); scripts/build_sure_wins.py.
- **Revisit if:** sure-win lines are too rare on dev deals to give a CI (then widen the card limit or add follows).


## 2026-12-08 — Behavior tests T1–T5: the pre-set rules (logged after the run; review M4)
- **Decision (Nate):** T1–T5 ran on dev deals seed 22 in three fields (self, heuristic, styles). Each test reports a rate (does the net do it?) and a gap (does it cost points?). A gap is the alternative's playout minus the chosen move's playout at the same decision. The alternative is the net's own top-Q move of the other kind, never the best move in hindsight. T1 risky leads (safe lead vs the chosen risky lead), T2 blocking (top-Q play vs pass), T3 bomb use (held back vs spent, next lead), T4 bomb-hand value (bias, points − Q, with vs without a bomb), T5 pattern bias (playout − Q per move type, shift vs self). Verdict rule as run: "error" when the CI is above 0 in all three fields, "field-specific" in some. Superseded for T1–T3 by the pooling entry below.
- **Alternatives:** Hindsight-best alternative (luck-inflated, H3). Rates as verdicts (a habit is not an error unless it costs points).
- **Rationale:** The rules were set in the stage 4 plan before the run, but never logged; this entry records them. T4 and T5 compare playout with Q, so they test calibration, not points lost.
- **Reference:** not triggered (diagnostic design on the existing playouts); scripts/error_tests/, docs/stage-plans/specialist_analysis.md stage 4.
- **Revisit if:** a test is reopened with a new alternative move.

## 2026-12-08 — T1–T3 verdict pools the three fields by deal (supersedes the all-three-fields rule)
- **Decision (Nate):** A T1–T3 gap is an "error" when the pooled gap's 95% CI is above 0. Pooled = every field's spots in one sample, bootstrapped by deal. "Field-specific" = some field's CI above 0 while the pooled CI is not. T4 keeps the all-three-fields rule and reads as calibration ("bias"). The table also reports, per gap row, the gap per hand (spots per net seat-hand × gap), the CI high per hand, the 80%-power minimum detectable gap per hand, and a small-n flag (n < 30). Rate differences (T2 near − far) never reach a verdict.
- **Alternatives:** All three fields above 0 (as run). Fisher or Stouffer combination of the three fields' p-values.
- **Rationale:** The fields share deals (heuristic's 500 are the first 500 of the 1,000), so they are correlated, not three independent replications; "all three above 0" was stricter than it looked and its false-negative rate unknown. Pooling by deal keeps the shared deals together in each draw. Fields weigh by spot count (self and styles dominate). Result: no pooled T1–T3 gap clears 0 (closest: bomb spent +0.100 [−0.009, +0.212] per spot, ≤ 0.005 points per hand). Pooled rows use their own rng, so every per-field CI is unchanged (214 of 214 rows identical).
- **Reference:** Efron & Tibshirani 1993 (cluster bootstrap: resample the independent unit); results/specialist_analysis/error_tests/behavior_tests/behavior_tests.{csv,json}.
- **Revisit if:** a field with new deals (not a prefix of seed 22) is added: then fields are independent and a per-field replication rule fits again.

## 2026-12-08 — Finding: stage 4 error search, R1/R2, sure wins and T1–T5 (dev deals seed 22)
- **Decision (Nate):** Recorded. Claim, restated per the review: against the three bot fields, no one-move deviation the net could make gains more than about 0.015 points per hand in any tested cell (the largest CI high per hand: T2 blocking, rival 4–13, heuristic field). R1/R2: rare cells show no weakness and no calibration loss. Missed sure wins: a rate-only measure (descriptive, Nate: "we were just trying to see how often"): 7.8% self, 15.1% heuristic, 9.8% styles of sure-win spots, cost about 0–0.8 points per 1,000 seat-games. T1–T3: no pooled error; T3 bomb spent is field-specific (heuristic +0.30 [+0.02, +0.57], n = 44; self positive, not significant). T4: no bias. T5: no consistent shift; single-field rows clear 0 (follow single heuristic +0.028 [+0.004, +0.052], lead multi-run styles +0.113, lead pair styles +0.023), unresolved. Seed checks (Q2): seeds 0–2 pick a different move from the dev net on 30–32% of choices in every field; on those choices the seed's move scores no better (9 gaps, −0.017 to +0.005, none above 0). Q's margin between its top two moves matches their playout gap within about 0.02 below a 0.3 margin; above 0.3, Q overstates the loss against weaker fields (styles −0.62 playout vs −0.78 Q), the same Q-low-vs-weak-fields effect as R2.
- **Alternatives:** —
- **Rationale:** Scope: one-move deviations, play then continues with the current policies; bot fields only. Errors needing a plan over several moves, or only punished by humans or exploit bots, are outside it.
- **Reference:** results/specialist_analysis/error_tests/ (behavior_tests, sure_wins, rare_cells, seed_checks), commits daa0f3a and this sitting's.
- **Revisit if:** a multi-move or human-field test finds an error these checks passed.

## 2026-12-08 — Correction to the 2026-12-08 A3 stricter-rule Finding and stale paths in the 2026-12-07 A3 Finding
- **Decision (Nate):** Correction only, no rule changes. (1) The A3 rationale says the two fields are "different deals and opponents". They share deals (heuristic's 500 are the first 500 of self's 1,000), so they differ in opponents only and are correlated; "both fields clear 0" is less unlikely by chance than stated. (2) The 2026-12-07 A3 Finding cites error_cells_ranked.csv and plot_value_profiles.py; both moved: now scripts/error_tests/error_cells.py and results/specialist_analysis/error_tests/.
- **Rationale:** Review M4. Append-only log, so the fix is a new entry.

## 2026-12-08 — Selection effect: the dev net was chosen on the deals it was analyzed on
- **Decision (Nate):** Noted as a risk. The dev net's config (seed 20, W1024, Adam 3e-4) was picked on seed-22 dev deals, the same deals every stage 3–4 analysis used. Any lever chosen from these findings is confirmed on sealed seeds 0–2 with a pre-registration, as the rules of evidence require; the analysis deals never become evidence.
- **Rationale:** Review N3, forking paths. Reading the same deals to pick both the net and the next lever can make a lever look better than it is.
- **Revisit if:** —

## 2026-12-09 — Finding: match-aware check, inconclusive; match-aware kept as a lever (bracket rule replaces the pre-set park rule)
- **Decision (Nate):** Recorded; option A. Match-aware play is not parked and stays a lever beside the aux head; "go" is not proven, so its own paired ablation (sealed deals, ≥3 seeds, pre-registered) decides it. Method: on 373 sampled decisions of 200 dev deals (seed 22; every 16th choice, top 3 moves by Q, R = 512 rollouts split into a choosing and a pricing half), each move's finish-order counts were priced at all 600 unfinished score vectors of the equal-skill match model (to 6, ties play on, cap 10), weighted by the vector's expected visits and scaled to a cost per match. Result, match-win chance the points pick gives up per match: held-out (lower bound) 1.39 pp [0.53, 2.38]; in-sample (upper bound) 2.44 pp [1.75, 3.20]; close spots (someone ≥ 4, net within 1) 0.80 [0.33, 1.31] / 1.38 [0.98, 1.85]. Picks differ on 11.2% of (decision, vector) pairs, 15.1% in close spots. 52.5% of the cost sits where own ≥ 3, top rival ≥ 4, within one point; scores ≥ 7 hold 0.26%.
- **Rule change:** The pre-set rule (park if the held-out CI upper end < 1 pp) is replaced by a bracket rule: park if the in-sample CI upper end < 1 pp; go if the held-out CI lower end > 1 pp; else inconclusive. Reason: the held-out price is biased low when the choosing half is noisy; at R = 32 the old rule read "park" (held-out −6.3 [−15.4, 0.27]) on noise alone, while in-sample read +5.9 [0.67, 11.2]. Neither rule parks on the full run.
- **Alternatives:** B: R = 1,024 and ~400 deals (~4× compute) to try to lift the held-out CI lower end above 1 pp. Not taken: the CI width is mostly deal-to-deal variation, and the result would still be a model estimate the ablation replaces.
- **Rationale:** Both bounds point above 1 pp; the decision here is only whether the lever is worth building, and the ablation measures real match wins.
- **Limits:** equal-skill match model (not measured matches); uniform re-deal of hidden cards; decision costs summed within a hand (first order); top 3 moves only; a match-trained net could change its whole style, which this cannot see.
- **Reference:** not triggered (diagnostic built on the engine and the match rule, web/server/index.js:269); scripts/match_aware/, results/specialist_analysis/match_aware/.
- **Revisit if:** the match-aware ablation lands under 1 pp, or the match rule changes.

## 2026-12-09 — Hand control redefined per deal (site score), from the card-interaction finding
- **Decision (Nate):** The site's control score answers "given my cards and the cards the other players had, how much did my play decide this game", as a 0–100 percentile among all dealt hands and opponent hands. The target becomes control per deal: E[net points − heuristic points | all four hands], seat 0, dev net seed20 u93750 against 3 dev nets. Predicted, not observed: one deal's realized difference takes 5 values (0 on 60.5% of 100,000 dev deals), so a percentile of it is mostly ties. The per-hand predictor (control_predictor.json, gain +0.048 [+0.016, +0.080]) stays as the hand-only baseline. The 6c ruler ranks deal predictions over the 100,000 dev deals (seed 22, 1,000 hands × 100 re-deals).
- **Alternatives:** Per-hand control (as built: averages the opponents out, so it cannot use the hand review's known opponent cards). Realized difference, replayed in the browser (no JS heuristic; 5-valued). Both not taken.
- **Rationale:** card_interaction showed opponents' cards carry two thirds of the points variance (own-cards share 0.334 [0.314, 0.355]) and the net's edge shrinks 0.19 per unit of opponents' summed opening Q [−0.21, −0.18]. In hand review and the scenario editor all four hands are known, so the site can score the opponents with the net it already runs.
- **Reference:** results/specialist_analysis/hand_control/hand_control.json (card_interaction); runs/specialist_analysis/hand_control_rows.jsonl. Software add-on output, never evidence; dev deals only.
- **Revisit if:** the site cannot compute opponents' opening Q, or the deal model does not beat the hand-only model.

## 2026-12-09 — Pre-registered: deal control predictor, nested ship rule
- **Decision (Nate):** Registered before any fit. Three nested least-squares models of the per-deal difference: (H) the 9 hand terms of control_predictor (intercept, strength_q, 7 card facts); (O) H + left_q, across_q, right_q (each opponent's opening Q on the deal); (I) O + strength_q × summed opponents' Q. Scored by 5-fold cross-validated R², folds and bootstrap by hand (all 100 re-deals of a hand in one fold and one draw), 10,000 resamples, paired. O ships over H iff the gain's 95% CI low end > 0; I ships over O by the same rule, checked only if O ships. The site uses the largest model that ships, with weights from one full-data fit. Fixed: N = 1,000 hands × 100 re-deals, no expansion. Low per-deal R² is expected (5-valued outcome) and is not itself a failure.
- **Alternatives:** Split by deal (leaks a hand across folds, inflates R²). Non-linear model (deferred; revisit only if I ships).
- **Rationale:** Same rule as the hand predictor (cross-validated gain, CI low end) so extra terms must earn their place on unseen hands.
- **Reference:** James et al., ISLR ch. 5 (cross-validation, bootstrap); Efron & Tibshirani 1993 (resample the independent unit: the hand).
- **Revisit if:** —

## 2026-12-09 — Owner probe run (a) recorded; probe capacity diagnosed before choosing a complexity control
- **Decision (Nate):** Run (a) (per-epoch validation, Adam weight decay grid {1e-4, 1e-3, 1e-2}, full-width linear probe, dev deals seed 22, 2,000 deals, 400 held out) is kept as a baseline, not the answer. Gap to the card-count floor, 95% deal-bootstrap CI: raw −0.0039 [−0.0060, −0.0018], z −0.0038 [−0.0047, −0.0029]; h1–h5 exactly the floor (0 epochs). The h1–h5 rows are a fit failure, not a negative result: the 1,024 → 416 probe (425k weights, ~1,440 independent train deals) memorizes from the first epoch (h5 validation 0.976 → 0.982 → 0.994 at epochs 0, 1, 6 while train falls 0.986 → 0.972), so early stopping returns the zero-weight start. Before choosing a complexity control, four scratch diagnostics read validation loss only (the test split stays untouched): (1) validation check every 5 batches; (2) stronger weight decay {0.1, 1.0}; (3) low-rank probe A = LR, rank r ∈ {4, 16, 64}; (4) PCA to k ∈ {16, 64, 256} (fit on train rows). Each runs on z (positive control: must recover about its −0.0038), raw and h5. Nate picks the control from the plot; it is then built in fit.py as one tested piece and all 7 readings rerun with it.
- **Alternatives:** Pick PCA-64 directly (unsupervised; drops owner signal that sits in low-variance directions, giving a new false "no signal"). More deals (the root fix for memorization; ~3× collect and over the laptop's 8 GB RAM). MDL probing (Voita & Titov 2020: report description length instead of accuracy/loss; a different measure, deferred). Dropout (reported as inconsistent).
- **Rationale:** The layer comparison (does owner signal survive from z into h1–h5) is the point of the stage, and run (a) cannot answer it. Hewitt & Liang find that "the typical practice of regularizing to reduce the generalization gap ... is insufficient", that linear probes "show a significant capacity for memorization", that rank constraints (A = LR) and the right weight decay give high-accuracy, selective probes while dropout "does not consistently" help and early stopping has "little impact" on part-of-speech; they picked rank 10 (default 1000) for the linear part-of-speech probe. The diagnostics test those controls here rather than copy their values.
- **Reference:** Hewitt & Liang 2019, Designing and Interpreting Probes with Control Tasks, EMNLP, §3 (complexity controls, Figure 4, Table 1); Voita & Titov 2020, Information-Theoretic Probing with MDL, §1–2; Alain & Bengio 2016. results/specialist_analysis/owner_probe/ (commit 4dccea0).
- **Revisit if:** no control lifts z to its run-(a) gap (then the diagnostic loop is broken), or every control leaves h5 at the floor (then record h1–h5 as "no linear owner signal detectable at this data size").

## 2026-12-09 — Owner probe complexity control: low-rank probe (Nate's pick)
**Decision:** the owner probe's linear map is factorized A = L R, x → r → card × owner logits (no nonlinearity, L starts at 0 so an untrained probe is the floor), with r ∈ {4, 16, 64} chosen on validation together with weight decay {1e-4, 1e-3, 1e-2}. All 7 readings rerun on the untouched test split; run (a) (full width, commit 4dccea0) kept as the baseline.
**Why:** capacity diagnostics on validation only (floor 0.97597). Gain over floor: rank 16 gave z +0.0050, raw +0.0094 vs full width z +0.0035, raw +0.0023; rank beat per-batch checking, weight decay 0.1/1.0 and PCA 16/64/256 on both. Rank 16 per layer: h1 +0.0044, h2 +0.0004, h3–h5 0 (global scaling identical). Hewitt & Liang 2019 §3: rank constraint is the control that works for linear probes; early stopping and dropout weak.
**Alternatives:** PCA-64 (worse on validation), more deals (costs collection time), MDL probing (Voita & Titov 2020; deferred).
**Revisit if:** test-split results disagree in sign with validation, or a stage 3 aux-head λ decision leans on the h3–h5 zeros.
**Reference:** Hewitt & Liang 2019 §3; scratch/probe_capacity.csv; commit f07954f.

## 2026-12-10 — Owner knowledge tested with oracle-input arms (step 2 of 4); dmc.py gains a default-off oracle path
- **Decision (Nate):** The aux-head question is split into four steps: (1) observable gap, (2) decision relevance, (3) attainable share, (4) recovery. Step 1 is done (owner probe). Step 2 trains oracle-input arms: the stage 5 arm protocol unchanged (base adam-lr3e-4 W512 at 120M, control seeds 20/21/23 already run; arms seed 20; end checkpoints 35000/36250/37500; 1,000 dev deals seed 22; arm_verdict against the control band; a candidate gets seed 21). Four arms, each given the true owners of the unseen cards in one rank group as a 104 × 4 one-hot appended to the state: oracle-2s, oracle-ak (A-K), oracle-low (3-Q), oracle-all (every unseen card). Self-play gives the block to every seat (one shared net). Pre-set reading: oracle-all must be a candidate on every field or the oracle path is called broken and no arm is read; a group whose arm ties or loses is parked for any aux head (no step 3); a group that is a candidate on both seeds goes to step 3 (a DouZero+-style predicted owner distribution fed in place of the truth). The 2026-12-07 rule that dmc.py training code is not touched is lifted for this optional path only: `oracle_ranks` config key, default (), with vanilla self-play samples byte-identical before and after (test). /ml-engineer Mode 2 spec and gates before any teapot run; every launch needs a 2-minute teapot probe estimate and Nate's yes.
- **Alternatives:** Rollout-searcher ladder on the laptop (measures the value of knowledge to a searcher, not the net; M5 search ties the net and the rollouts judge it in a uniform-belief world, decision log line 1176); straight to aux-head arms (a negative result cannot separate "knowledge useless" from "head failed to learn it"); a truth-only oracle without step 3 (oracle gain can far exceed what is observable: late 3-Q observable gap −0.021 nats per card against −0.98 for the truth).
- **Rationale:** Step 1 (owner probe, dev deals seed 22, 2,000 deals, commits 0850364, ba4ce59, 057b713): the observation holds owner information mostly on the 2s late in the hand (raw-mlp −0.124 nats per card on late 2s); the net keeps it (h1 −0.132); h1 drops late A-K (raw −0.011, h1 −0.002) and late 3-Q (state −0.021, h1 −0.002); h1-mlp = h1, state-mlp = state, history-mlp −0.0065 = z-mlp (the LSTM keeps what the 15-move window holds); the probe is data-limited (learning curve still falling at 1,440 train deals). Oracle-input agents are the standard way to measure what perfect hidden information is worth to a learned policy (Suphx oracle agent; PerfectDou perfect-information features). Off-consensus note (§2): an all-seat oracle trains against opponents that also see everything, then is scored against normal fields; Suphx trains its oracle agent the same way, and oracle-all is the known-answer check that the path works.
- **Reference:** Li et al. 2020 Suphx §3.3; Yang et al. 2022 PerfectDou §3.1; Zhao et al. 2022 DouZero+ (hand predictor fed as input); Hu & Foerster 2020 SAD §6.2 (aux card head hurts at 3–5 players). Shelving pending. results/specialist_analysis/owner_probe/.
- **Revisit if:** oracle-all is not a candidate (path broken), or teapot cost per arm exceeds 2× the base's 1.56 h.
- **Addendum (Nate, same day, Mode 2 spec agreed):** the oracle block has O = 8 owner columns (MAX_PLAYERS; matches owner_labels in every config; unused columns stay zero), so x' is 1,984 + 832 wide. `oracle_ranks` is read with config.get, not added to NET_CONFIG_KEYS (old stage 5 configs stay loadable). A second frozen-file exception: `src/stacker/evaluate.py` binds the freshly dealt HandState to an agent flagged `needs_true_state` (rotation_scores, mixed_table_differences); every other agent is unchanged. The oracle agent gets the whole HandState and only oracle_owner_block limits what it reads; a no-leak test (field agents' encodings equal vanilla) guards it.

## 2026-12-11 — Finding: oracle-all fails its known-answer gate; remaining oracle arms not run
- **Decision (Nate):** Recorded. oracle-all (seed 20, W512 Adam 3e-4, 120M, all unseen-card owners appended to the state) against the base 3-seed mean, end checkpoints 35000/36250/37500, 1,000 dev deals seed 22, paired 95% CI: heuristic +0.0051 [−0.0092, +0.0197] tie; greedy +0.0023 [−0.0101, +0.0141] tie; mixed-styles −0.0107 [−0.0189, −0.0024] loses; mixed-nets −0.0175 [−0.0253, −0.0094] loses. The checkpoint 12,500 screen had already shown no gain. Under the pre-set reading (2026-12-10) oracle-all is not a candidate on every field, so the oracle path is called broken and no arm is read: oracle-2s, oracle-ak and oracle-low are not run. Negative result kept.
- **Not yet claimed:** "owner knowledge is not what limits the specialist". That reading needs the oracle path shown to work at eval first. Evidence for: training loss ends at about 0.29 against the base's 0.31 (the net uses the block in training); tests pin the eval block to the live hand (test_oracle_eval). Missing: a check that the block helps the net's Q at eval as well.
- **Alternatives:** Run the three group arms anyway (about 4 h each; the rule says no arm is read, and each is a subset of oracle-all). Read the result as "information does not help" now (rejected: it overrides the pre-set rule without a check).
- **Rationale:** The known-answer gate exists to separate a broken path from a useless input; only a check on the eval path can make that split.
- **Reference:** teapot oracle worktree results/specialist_explore/arms_oracle.json, arms_oracle_verdicts.csv, arms_oracle_*.png (not yet in the repo); commit 13746ed.
- **Revisit if:** the eval-path check shows the block reaches the net's Q at eval (then reword as a Finding on information value), or shows it does not (then the path is broken: fix and rerun oracle-all).

## 2026-12-11 — Finding: the oracle path works at eval; card locations sharpen the net's value estimate, not its play (supersedes "path broken" above)
- **Decision (Nate):** The revisit clause of the entry above fired: the eval-path check passed, so oracle-all's result is reworded as a Finding on information value. The oracle path is not broken. Knowing every unseen card's owner makes the net's Q a better predictor of final points, but does not make it play better against any field. Card locations are not what limits the specialist's play. oracle-2s, oracle-ak and oracle-low stay not run (each is a subset of a block that gave no play gain); no group goes to step 3 (attainable share), so no aux owner head is built from this chain.
- **Evidence:** eval-path check, 200 dev deals seed 22, checkpoint 37500 of base seed 20 and oracle-all seed 20, squared error of the played move's Q against the seat's final points, 95% deal-bootstrap CI. Oracle net playing every seat (its own games): base 0.291, oracle true block 0.270, oracle fake block (hidden cards re-dealt, counts kept) 0.304; true − base −0.022 [−0.030, −0.013], true − fake −0.034 [−0.043, −0.027]. Base net playing every seat: base 0.290, true 0.287, fake 0.314; true − base −0.003 [−0.013, +0.007], true − fake −0.027 [−0.034, −0.020]. The fake block hurts in both, so the block reaches the net at eval; on its own games the block lowers error about 7%, as in training (loss 0.29 vs 0.31). The base-plays tie is expected: a Q predicts points for the play it was trained on.
- **Alternatives:** Keep "path broken" (rejected: the true-vs-fake gap rules it out). Run the group arms anyway (rejected: no play gain from the full block).
- **Rationale:** Q = state value + a small per-move advantage. Perfect owner knowledge mostly improves the state-value part; the per-move ranking, which sets play, does not get better under this learning method (Monte-Carlo returns, variance about 0.6). Gains, if any, are expected from search or lower-noise targets, not from more inputs. Next: a cheating-search check (true hands + playouts vs the specialist) sizes what information plus planning is worth.
- **Reference:** scripts/oracle_arms/eval_path.py, run_eval_path.py; results/specialist_explore/oracle_eval_path/; results/specialist_explore/arms_oracle*.
- **Revisit if:** a second oracle-all seed is a candidate on any field, or the cheating-search check shows information plus planning beats the specialist by a wide margin (then information matters and the learning method is what fails to use it).

## 2026-12-11 — Finding: cheating search beats the specialist; most of the gain is the exact opponent model
- **Decision (Nate):** Recorded. A search player that sees every hand takes the specialist's top 3 moves by Q, plays each out once with the specialist in every seat, and plays the best. Against the greedy specialist in the same seat, 4 rotations per deal, 200 dev deals seed 22, points per hand, 95% deal-bootstrap CI: field ε 0 +0.544 [+0.505, +0.583] (overrides 6.3%); ε 0.1 +0.286 [+0.241, +0.334]; ε 0.25 +0.108 [+0.060, +0.155] (overrides 10.1%). ε is the chance a field seat plays its 2nd or 3rd best move; playouts still assume the greedy net. Null check: top_moves 1 gives exactly 0.
- **Reading:** "large" at every ε under the pre-set +0.05 rule. About 80% of the ε 0 gain comes from the exact opponent model. The eval-path entry's revisit clause fires only in part: information plus planning helps, but only +0.11 is left with a wrong opponent model.
- **Alternatives:** Read the ε 0 number as the value of information (rejected: there each playout is the exact future).
- **Rationale:** Perfect-information Monte Carlo search (Long et al. 2010) fixes the hidden cards and plays each move out. A noisy field separates knowing the hands from knowing the opponents.
- **Reference:** scripts/oracle_arms/cheating_search.py, run_cheating_search.py; results/specialist_explore/oracle_cheating_search/summary*.json; commits 7303c16, 1b4ef46, 76bee3c, 0a0810a. Diagnostic on dev deals, not evidence.
- **Revisit if:** averaging noisy-opponent playouts recovers a large share of the ε > 0 gain.

## 2026-12-11 — Finding: honest search needs a hand guess with keep_true ≳ 0.75 to beat the specialist
- **Decision (Nate):** Recorded. Honest top-3 search: each of the specialist's top 3 moves is scored over k = 16 guessed deals, shared by every move. A guess keeps each unseen card with its true owner with probability p (keep_true); the rest are pooled and dealt back by count. Against the greedy specialist, field ε 0.25, 200 dev deals seed 22, points per hand, 95% CI: p 0 −0.030 [−0.089, +0.030]; p 0.25 −0.004 [−0.063, +0.056]; p 0.5 +0.034 [−0.023, +0.090]; p 0.75 +0.100 [+0.044, +0.158]; p 1 (cheating) +0.108 [+0.060, +0.155].
- **Reading:** The +0.05 rule reads p 0 only: no gain. The CI clears 0 only at p 0.75. Override rate is about 29% at p < 1 vs 10% at p 1: wrong guesses make search change the move more often.
- **Caveat:** keep_true is not accuracy. A shuffled card still lands with its true owner by chance, so the expected correct share is p + (1 − p)·u, with u set by the hand sizes.
- **Alternatives:** Read p 0.5 as a gain (rejected: CI spans 0).
- **Rationale:** The curve sets the bar a real hand predictor must reach before honest search is worth building. The next step converts predictors to the same scale (equivalent keep_true).
- **Reference:** scripts/oracle_arms/cheating_search.py partial_redeal, HonestSearchAgent; results/specialist_explore/oracle_cheating_search/honest_curve_k16_field-eps0.25.{csv,png}; commits b2e2b21, 225b64c. Diagnostic on dev deals, not evidence.
- **Revisit if:** a real predictor reaches equivalent keep_true ≥ 0.5 (then the paired eval with that predictor decides).

## 2026-12-12 — Finding: the owner probe sits at equivalent keep_true 0.016; it gives search no usable guess
- **Decision (Nate):** Recorded. The owner probe's held-out odds, converted to the honest-search keep_true scale: p_eq = (m − u)/(1 − u), m = mean P(true owner) over unseen test cards, u = the count floor's mean (= the chance a shuffled card lands with its true owner). Dev rows n 2,000 seed 22, same split and grids as 2026-12-10 (raw accuracy reproduced 0.4531), 400 test deals, 95% deal-bootstrap CI: u 0.3925; raw m 0.4023, p_eq 0.016 [0.015, 0.017]; state 0.016 [0.015, 0.017]; raw-mlp 0.016 [0.014, 0.017]; z 0.005 [0.005, 0.006]. raw is calibrated: stated vs share true within 2 points in every bin (10 bins, 106 to 343k guesses each).
- **Reading:** Every reading sits at the curve's no-gain end (interpolated gap ≈ −0.03). The probe is far below the revisit bar (0.5) of the entry above; plugging it into search is not run.
- **Not claimed:** "no predictor can reach the bar". The probe is one learner, data-limited; the ceiling (likelihood-weighted guesses under the field's own policy) answers that, under the rule below.
- **Caveat:** p_eq matches per-card accuracy; search uses whole guessed hands. Probe states are self-play dev games, curve states are search decisions against an ε 0.25 field.
- **Reference:** scripts/owner_probe/keep_true_scale.py, run_keep_true_scale.py; results/specialist_analysis/owner_probe/keep_true_scale.{csv,json,png}; commits be575d9, 4654990, 1032b89, 6f15c59, 36ca5a6. Diagnostic on dev deals, not evidence.
- **Revisit if:** a stronger learned predictor is built (then rerun the scale on it).

## 2026-12-12 — Pre-registered: reading rule for the weighted-guess ceiling
- **Decision (Nate):** Set before any ceiling code. The ceiling predictor samples count-consistent deals and weights each by the product over past rival moves of π(actual move | rival's view in that deal), π = the field's own move mix; its owner odds are scored with run_keep_true_scale's ruler (p_eq with 95% deal-bootstrap CI, plus calibration and effective sample size) on dev rows only.
  - **p_eq CI low ≥ 0.5** → build its sampler into HonestSearchAgent in place of partial_redeal and run the paired eval (k 16, ε 0.25, 200 dev deals seed 22; 2-minute teapot probe, ETA, Nate's yes). That eval, not p_eq, decides whether search helps.
  - **p_eq point < 0.25** → honest search closes for Phase A: even the exact opponent model cannot make guesses good enough. Negative result kept; next step `pa-s3-decision`.
  - **Between** → stop and decide with Nate; nothing is built by default.
  - The ceiling is read only if it is calibrated (stated vs share true within 5 points in every bin with ≥ 1,000 guesses) and its median effective sample size per decision is ≥ 20; otherwise the run is called unreadable and the sampler is fixed first.
- **Alternatives:** Plug the ceiling into search directly (costs a teapot eval per try; p_eq is free and ranks predictors first). Read only the probe (rejected: the probe is a floor, not a bound).
- **Rationale:** 0.5 is the entry above's revisit bar; the curve's CI clears zero only at 0.75 and its point crosses zero near 0.27, so below 0.25 no plausible gain is left.
- **Revisit if:** the ceiling is unreadable (calibration or ESS fails).
- **Sources:** Rebstock et al. 2019, arXiv 1905.10911 §III Alg. 1 (Policy Inference: weight sampled worlds by Π π(observed action); exact when π is the true policy; read in full) — shelf `rebstock-2019-policy-based-inference`. Same paper §IV-B: cheating inference played worse than CLI in suit/grand, so a better guess need not convert to search strength (why the paired eval, not p_eq, decides). Solinas et al. 2023, arXiv 2311.14651 §2.2-2.3 (target = reach-probability posterior; zero-reach histories invalid); its IS-vs-MCMC comparison read via summary only — shelf `solinas-2023-history-filtering`. Neither paper reports ESS; the ESS condition is this project's addition.

## 2026-12-12 — Decision: uniform guessing cannot read the ceiling; sampler moves to MCMC
- **Decision (Nate):** The weighted guess's uniform sampler fails the pre-registered ESS bar, so the run is unreadable (rule above) and the sampler is replaced by MCMC (card swaps, accepted by likelihood ratio) before any ceiling reading. Laptop probes, 5 dev deals seed 22, every 3rd field decision (50 decisions), field = BASE_RUN checkpoint 37500:
  - K 64: median ESS 1.6, all guesses ruled out at 32% of decisions, 0.68 s per decision per worker; p_eq 0.037 [0.021, 0.053].
  - K 1024: median ESS 9.3, all ruled out at 16%, 9.3 s per decision per worker; p_eq 0.100 [0.072, 0.121].
  - By decision index (K 64 → K 1024, median ESS / share ruled out): 0–9: 4.9 / 20% → 36.4 / 5%; 10–19: 0.0 / 53% → 2.2 / 33%; 20–29: 1.0 / 36% → 9.3 / 18%; 30+: 11.6 / 0% → 184.5 / 0%.
- **Reading:** 16× more guesses gives about 6× the median ESS, and mid-game still has a third of decisions with no surviving guess. The p_eq values are not readings: ruled-out decisions fall back to the count floor and pull p_eq toward 0, so they rise with K.
- **Alternatives:** Raise K further (rejected: median 20 needs K ≈ 4,000, about 37 s per decision; a 200-deal run is ~8 h on the laptop and mid-game would still fail). Drop ruled-out decisions (rejected: selects easy decisions, biases p_eq up).
- **Rationale:** Uniform proposals waste almost every draw once rivals have made 10+ moves: almost no random deal explains all of them. MCMC proposes from the current deal, so it stays where the moves are explained (Solinas et al. 2023 §2.3 compares IS and MCMC for history filtering; read via summary only).
- **Reference:** scripts/oracle_arms/weighted_guess.py, run_weighted_guess.py; results/specialist_analysis/weighted_guess/ceiling_dev_n5_seed22_k{64,1024}_stride3.{npz,json,csv}; commits b99c097, e48a48b. Diagnostic on dev deals, not evidence.
- **Revisit if:** MCMC also fails the ESS bar (then the ceiling is called unreachable with this field net's cost, and the pre-registered rule needs Nate).

## 2026-12-12 — Decision: ESS and burn-in for the MCMC ceiling
- **Decision (Nate):** For the MCMC sampler, ESS = the number of chain endpoints that explain every past rival move (feasible); chains start from independent uniform guesses, so endpoints are independent draws. The pre-registered bar (median ESS ≥ 20) reads as ≥ 20 feasible endpoints per decision. Burn-in check: the ceiling is read only if S and 2S steps per chain give the same p_eq within its 95% CI. No feasible endpoint → floor odds, ESS 0, as before.
- **Alternatives:** Autocorrelation ESS over every chain state (rejected: needs a per-card summary statistic and tuning; endpoint counting is exact for independent chains).
- **Rationale:** 1/Σw² only applies to weighted guesses; an MCMC chain's states are correlated, so only independent endpoints count as separate draws.
- **Revisit if:** endpoints prove too costly (then thin each chain and use an autocorrelation ESS).

## 2026-12-12 — Finding: full-game MCMC ceiling (dev n100) is unreadable; p_eq rises late
- **Runs:** 100 dev deals seed 22, stride 6 (574 decisions), 32 chains, 100 and 200 steps, teapot, commit 8c3e4c9; files in results/specialist_analysis/weighted_guess (9bd620b).
- **Numbers:** p_eq 0.074 [0.066, 0.082] (100 steps), 0.085 [0.076, 0.095] (200 steps). Median ESS 27 / 31 (passes). Burn-in diff (200 − 100, paired over deals) +0.011 [+0.004, +0.019]: fails. Calibration (bins ≥ 1,000 guesses) off by up to ~16 pts, overconfident at both ends: fails. So the pre-registered rule can't be applied yet.
- **Diagnostic only (not pre-registered):** p_eq by unseen-card count at 200 steps: 26–39: 0.02; 21–25: 0.08; 16–20: 0.18; 11–15: 0.47; 6–10: 0.67; 0–5: 0.87.
- **Reading:** unconverged chains pull p_eq toward the floor, so these are lower bounds. Part of the calibration gap is a selection effect from 32-endpoint counts (planned fix: split-half bins, stage B).
- **Next:** A (the late-only oracle check below), then B (speedups, 64 chains × 400+ steps, split-half calibration).

## 2026-12-12 — Pre-registration: late-only oracle check (A)
- **Question:** does a search used only late in the game pay off, either with perfect hands or with guesses about as good as the honest late guess?
- **Cutoff:** search only when ≤ 15 cards are unseen by the searching seat (rivals' hands plus the aside, from public card counts); above that, play the specialist's top move. Chosen from the ceiling diagnostic above (p_eq ≈ 0.5–0.9 at ≤ 15 unseen).
- **Runs:** 200 dev deals seed 22, field ε 0.25, top 3 moves, paired against the greedy specialist on the same deals and rng names (the same deals as the full-game keep_true curve). (1) Cheating search with the cutoff (p 1.0). (2) Honest search k 16, keep_true 0.5, with the cutoff.
- **Reading rule (Nate, set before the runs):** late p 1.0 CI high < +0.05 pts/hand → late-only search has no headroom; the late path closes with no sampler work. Late p 0.5 CI low > 0 → an honest late-only search is worth building (next: a late-game ceiling pre-registered on fresh dev deals, then an honest MCMC search with a paired eval). Otherwise inconclusive → decide with Nate.
- **Caveat:** the cutoff was chosen on seed-22 ceiling data; the oracle gap is a separate measurement, so this is a dev diagnostic. Any claim about an honest late-only search needs fresh deals.

## 2026-12-12 — Finding: late-only search pays, with perfect hands and with p 0.5 guesses (check A)
- **Runs (as pre-registered above):** 200 dev deals seed 22, field ε 0.25, top 3, search only at ≤ 15 unseen cards, paired against the greedy specialist; teapot, commit 3aa5518. Files: results/specialist_explore/oracle_cheating_search/{summary,per_deal}_late-u15_*; commit 3f9f0ab.
- **Numbers (points per hand, 95% deal-bootstrap CI):** cheating (p 1.0) +0.049 [+0.031, +0.068]; honest k 16, keep_true 0.5 +0.034 [+0.011, +0.055]. Searched turns 1,797 / 1,752.
- **Reading by the pre-registered rule:** p 1.0 CI high (+0.068) is not < +0.05, so the late path has headroom; p 0.5 CI low (+0.011) > 0, so an honest late-only search is worth building.
- **Context:** full-game p 0.5 was +0.034 [−0.022, +0.090]: the same point, but late-only cuts the noise, because early searches on poor guesses no longer add variance or harm.
- **Caveats:** dev diagnostic on the seed the cutoff was chosen from. keep_true 0.5 stands in for a real sampler, whose late p_eq (0.47 at 11–15 unseen) is a lower bound from unconverged chains.

## 2026-12-12 — Decision: the cutoff dial (honest late-game MCMC search)
- **Decision (Nate):** build an honest search that searches only at or below a cutoff of unseen cards, using MCMC guesses, and step the cutoff earlier while it keeps paying. Steps:
  - **Dial 0:** oracle cutoff sweep (cheating and p 0.5 at cutoffs 20/25/30) to see where the gain lives. Done, see the Finding below.
  - **Dial 1 (speedups):** 1a profile; 1b batch net calls within a guess; 1c rescore only the rivals a swap touches; 1d batch across chains, only if it pays. Each one exact, tested against the slower path. Nate chose (2026-12-13) to build 1b and 1c before the search, rather than only if tuning shows long runs.
  - **Dial 2 (the search):** 2a `mcmc_guessed_deals` returns the feasible chain endpoints as full guessed deals, and `mcmc_owner_odds` is rewritten on top of it; 2b `MCMCSearchAgent`, a HonestSearchAgent subclass with search_cutoff (too few feasible endpoints → search over those; none → uniform guesses), with a no-leak test (same observation and rng, true rival hands differ → same move); 2c `--sampler mcmc --chains --steps` in run_cheating_search.
  - **Dial 3:** tune chain length on a fresh dev seed: raise steps S until p_eq at S and 2S agree within CI; the probe also gives the ETA.
  - **Dial 4:** pre-register the eval seed, chains and steps, cutoff order 15 → 20 → 25, the stepping rule (step earlier while CI low > 0 and the point is ≥ the previous cutoff's), and the dev pass bar (CI low > 0) and confirm plan.
  - **Dial 5:** dev paired evals, 200 deals on the eval seed, ε 0.25, top 3, k = the feasible endpoints of 16 chains; a probe, ETA and Nate's yes before each cutoff.
  - **Dial 6:** confirm the earliest passing cutoff only, as a separate approval: test seeds 0–2, nets from seeds 20/21/23, duplicate-deal paired eval, CI low > 0 pooled.
- **Dropped:** B4–B6 (full-game ceiling work: 64 chains × 400+ steps, split-half calibration). The full-game ceiling is no longer the question; the late game is. **Deferred:** B7.
- **Alternatives:** Late-only at 15 with no dial (rejected: Dial 0 shows most of the gain lives at 20–25). Keep reading the full-game ceiling first (rejected: early guesses are near the floor, so it can't pass, and search there hurts).
- **Rationale:** check A says late search pays with p 0.5 guesses; the remaining question is how early real guesses stay good enough.
- **⚑ §2 note (off-consensus, accepted):** the search's guesses and playouts assume the field is exactly the ε 0.25 specialist. Against that field the gain is an upper bound on what a real opponent allows; any claim beyond this field needs its own eval.
- **Revisit if:** tuning (Dial 3) shows chains can't reach feasible deals at a cutoff in a usable time. That is already a risk at 25: 2 of 16 chains were feasible after 100 steps (2026-12-14 entry).

## 2026-12-12 — Finding: most of the perfect-hands gain lives at ≤ 25 unseen cards (Dial 0)
- **Runs:** 200 dev deals seed 22, field ε 0.25, top 3, paired against the greedy specialist; teapot, commit 3aa5518, 21:31–21:40 PST. Files: results/specialist_explore/oracle_cheating_search/{summary,per_deal}_late-u{20,25,30}_*, honest_curve_k16_field-eps0.25.{csv,png}; commit 76d621b.
- **Numbers (points per hand, 95% deal-bootstrap CI):**

  | Search at ≤ … unseen | Cheating (p 1.0) | Honest k 16, p 0.5 | Searched turns (cheat / honest) |
  |---|---|---|---|
  | 15 | +0.049 [+0.031, +0.068] | +0.034 [+0.011, +0.055] | 1,797 / 1,752 |
  | 20 | +0.064 [+0.040, +0.089] | +0.044 [+0.010, +0.078] | 2,661 / 2,634 |
  | 25 | +0.090 [+0.056, +0.124] | +0.066 [+0.029, +0.105] | 3,605 / 3,548 |
  | 30 | +0.099 [+0.059, +0.140] | not run | 4,555 |
  | every turn | +0.108 [+0.060, +0.155] | +0.034 [−0.023, +0.090] | |

- **Reading:** about 85% of the full-game cheating gain (+0.090 of +0.108) is at ≤ 25 unseen cards. Honest p 0.5 gains through 25 but loses the gain over the whole game, so early searches on poor guesses hurt.
- **Caveats:** p 0.5 overstates real guess quality at 20–25 unseen (ceiling p_eq 0.08–0.18 there, a lower bound). Cutoffs are compared by eye; there is no paired test between cutoffs. Dev diagnostic only.
- **Next:** the cutoff dial (entry above), starting at Dial 1.

## 2026-12-14 — Decision: two-call guess scoring (speedup 1b)
- **Decision (Nate):** `rival_log_likelihoods` (weighted_guess.py) scores a guessed deal's rival turns with a choice in two batched net calls, the first FIRST_CHUNK = 2 turns and then the rest, stopping after the first call if a move there is outside the field's top 3. It replaces one net call per rival move. Per-seat totals are returned (for speedup 1c); `guess_log_likelihood` is their sum. The ranking and ε-odds rules are shared with the field through `rank_by_q` and `field_odds_from_q` (cheating_search.py), so the scorer and the field can't drift apart.
- **Evidence (laptop, dev seed 22, the decisions nearest 15/20/25 unseen cards; scratch/profile_mcmc*.txt, scratch/death_positions.txt; engineering, not evidence):**
  - Dial 1a profile, one call per move: 13.9 / 3.1 / 2.0 ms per guess score at ~15 / ~20 / ~25 unseen. At ~15, net calls take 52% (single-row call overhead) and legal_actions 32%.
  - One batched call for the whole trace: 9.8 / 6.3 / 6.2 ms. Faster late, 2–3× slower earlier, because it loses the early stop.
  - Where proposals die in running chains (16 chains × 100 steps, steps 50–99): legality check 0% at every cutoff; top-3 check in rival moves 1–4: 9% / 62% / 91%; later: 57% / 20% / 8%; survive: 34% / 18% / 1%. So a cheap legality pre-check catches nothing; the early stop needs the net.
  - Size of the first chunk (1 / 2 / 3 / 4 / 6), ms at ~15/~20/~25: 9.4/3.2/3.9, 10.1/2.8/2.2, 9.5/3.2/2.4, 9.5/3.3/2.7, 9.3/3.7/3.4 (noise about ±0.3 ms). 2 is best at ~20 and ~25 and flat at ~15.
- **Alternatives:** One batched call (rejected: slower at 20–25 unseen, where most proposals die in a few moves). Doubling chunks 1, 2, 4, 8… (rejected: about 5 calls for a surviving guess, no gain over two calls where most die early). Legality pre-check, then one call (the same as one call: legality never rules a proposal out). Keep one call per move (rejected: 1.4× slower at ~15 unseen, the cutoff with the most net work).
- **Rationale:** Result net gain is about 1.4× at ~15 unseen and about even at 20–25. 1b is a small win; 1c (rescoring only the rivals a swap touches) is the larger expected speedup.
- **Check:** `test_batched_score_matches_one_call_per_move` (tests/oracle_arms/test_weighted_guess.py): per-seat totals equal the one-call-per-move loop within 1e-6 on true, near-true and uniform guesses, and ruled-out guesses agree exactly. A mutation reading the wrong Q row fails it.
- **Side finding for Dial 3:** at ~25 unseen, only 2 of 16 chains ended on a deal that explains the rival moves after 100 steps. Chain length or the starting guess must be tuned before an honest search at cutoff 25 means anything.
- **Revisit if:** 1c changes where the time goes, or the teapot probe shows different per-call overhead.

## 2026-12-14 — Decision: skip speedup 1d (batch net calls across chains) for now
- **Decision (Nate):** 1d is not built. After 1b and 1c a guess scores in ~2.5 ms at ~20–25 unseen cards and ~8 ms at ~15 (laptop, scratch/profile_mcmc_1c.txt); 1c commit fdf912b.
- **Rationale:** batching across chains makes the chain loop step all chains in lockstep, which is harder to read and test, for a gain not yet sized. Dial 3's probe gives the real seconds per searched turn.
- **Revisit if:** the Dial 3 ETA for a 200-deal dev eval is too long to run.

## 2026-12-14 — Pre-registered: sampler tuning before building the search (Dial 3 moved ahead of Dial 2)
- **Decision (Nate):** measure the honest MCMC sampler's accuracy at the late cutoffs first, and build the search (Dials 2a–2c) only for cutoffs whose guesses are good enough. The cheat-knob runs used keep_true 0.5; earlier MCMC readings were 0.47 at 11–15 unseen and 0.08–0.18 at 20–25 (unconverged, 2026-12-12 Finding), so building first would mostly measure that gap the costly way.
- **Seeds:** tuning seed 40 (dev deals); eval seed 41 reserved for Dial 5. Neither was used before (decision log and notebook searched 2026-12-14).
- **Decisions measured:** every ε 0.25 field decision with ≤ 25 unseen cards (`run_weighted_guess --max-unseen 25 --stride 1`), BASE_RUN checkpoint 37500 field. Readings over the decisions at ≤ 15, ≤ 20 and ≤ 25 unseen, because a search with cutoff c searches every turn at or below c.
- **Chains:** 16 per decision (the k the search would use). Steps ladder S = 100 → 200 → 400 → 800, climbed only while some cutoff is not settled.
- **Settled at S:** for a cutoff, p_eq(2S) − p_eq(S), paired over deals (same bootstrap draws), has a 95% CI containing 0 (the burn-in rule of 2026-12-12). The cutoff is then read at 2S.
- **Deals:** set from the S 100 probe so the ≤ 15 p_eq CI half-width is about 0.05 (expected ~50 deals); fixed before the ladder runs and recorded in the brief.
- **Bars, per cutoff, at its settled reading:** p_eq CI low ≥ 0.5 (the keep_true at which late search paid, 2026-12-12) AND median feasible endpoints ≥ 8 of 16 (enough guesses for the search's average).
- **Reading:** a cutoff passing both bars earns the build (2a–2c), then Dial 4 pre-registration and the Dial 5 paired eval. None passes → a library pass on chain starts (warm start, sequential construction), re-measured with this rule on seed 40; still none → honest search closes for Phase A, logged as a negative result. A cutoff that never settles by S 800 counts as not passing.
- **§2 caveat:** p_eq scores cards one at a time; playouts use whole deals, so passing earns a paired eval, not a claimed gain.
- **Output:** results/specialist_analysis/weighted_guess/ (runs) and tuning report files from `scripts/oracle_arms/tuning_report.py`.

## 2026-12-14 — Finding: sampler tuning, only ≤ 15 unseen cards passes
- **Runs (as pre-registered above):** 64 dev deals seed 40 (set from the S 100 probe), every ε 0.25 field decision with ≤ 25 unseen cards, 16 chains, S = 100 → 200 → 400 → 800; teapot, commit 046fd2f. Files: results/specialist_analysis/weighted_guess/ceiling_dev_n64_seed40_mcmc_c16_s{100,200,400,800}_stride1_u25.json, tuning_ceiling_dev_n64_seed40_mcmc_c16_s100_stride1_u25.{csv,json,png}.
- **Numbers (p_eq, 95% deal-bootstrap CI; change = paired p_eq(2S) − p_eq(S)):**

  | Cutoff (decisions) | S 100 | S 200 | S 400 | S 800 | Change 400 → 800 | Median feasible |
  |---|---|---|---|---|---|---|
  | ≤ 15 (542) | 0.533 | 0.576 [0.528, 0.625] | 0.593 [0.546, 0.641] | 0.598 [0.549, 0.647] | +0.005 [−0.007, +0.018] | 16 |
  | ≤ 20 (816) | 0.323 | 0.349 | 0.371 | 0.395 [0.366, 0.426] | +0.024 [+0.011, +0.038] | 16 |
  | ≤ 25 (1,059) | 0.215 | 0.241 | 0.257 | 0.277 [0.254, 0.300] | +0.020 [+0.008, +0.031] | 16 |

  Changes at ≤ 15: 100 → 200 +0.043 [+0.025, +0.062], 200 → 400 +0.017 [+0.003, +0.032]. Cost on teapot (one core per worker): 40 / 76 / 145 / 283 s per decision at S 100 / 200 / 400 / 800.
- **Reading by the pre-registered rule:** ≤ 15 settles at S 400 (read at S 800: CI low 0.549 ≥ 0.5, 16 ≥ 8 feasible), so it passes and earns the build (Dials 2a–2c). ≤ 20 and ≤ 25 never settle by S 800, so they do not pass; both are far under 0.5 anyway.
- **Caveats:** p_eq scores cards one at a time (§2 caveat above). Dev diagnostic; the search's gain is measured only by the Dial 5 paired eval.

## 2026-12-14 — Decision: the ≤ 15 search uses S 200, not the settled S
- **Decision (Nate):** the honest search runs at cutoff 15 with 16 chains × 200 steps.
- **Alternatives:** S 400 (the settled S; +0.017 p_eq for 1.9× the cost); S 800.
- **Rationale:** S 200 still clears the bar (CI low 0.528) and costs half. On the keep_true curve a 0.02 p_eq drop is worth about 0.005 points per searched hand (slope ≈ 0.26 points per unit p between 0.5 and 0.75), well under the eval's CI width.
- **⚑ Note:** S 200 is not settled by the pre-registered rule (200 → 400 CI excludes 0), so the guess quality at S 200 is a slightly unconverged reading; the paired eval measures the search as built, so this changes no claim.
- **Revisit if:** the Dial 5 eval at S 200 lands near 0 with CI low ≤ 0 (then S 400 is the next try before closing the cutoff).

## 2026-12-19 — Pre-registered: honest late MCMC search, dev eval (Dial 5) and confirm plan (Dial 6)
- **Decision (Nate):** Set before any eval of `MCMCSearchAgent` (commits dff069d, 5fbc461, 53c7671).
  - **Hypothesis:** the honest top-3 search at ≤ 15 unseen cards, with guesses from 16 MCMC chains × 200 steps, scores more points per hand than the greedy specialist against the ε 0.25 field.
  - **Dev eval (Dial 5):** 200 dev deals, seed 41 (reserved, never used). Net and field: BASE_RUN checkpoint 37500 (W512 seed 20); field noisy_specialist ε 0.25. 1v3, all 4 rotations, paired against the greedy specialist on the same deals and rng names. Points per hand, 95% deal-bootstrap CI. Command: `run_cheating_search --sampler mcmc --search-cutoff 15 --field-epsilon 0.25 --seed 41 --deals 200`.
  - **Reading:** CI low > 0 → pass; Dial 6 goes to Nate as a separate yes. CI low ≤ 0 with point ≥ 0 → one rerun at S 400 on the same deals, same rule (the 2026-12-14 revisit clause; the only retry). Point < 0, or a failed retry → the late MCMC search closes for Phase A; negative result kept.
  - **Reported, not read:** searched turns, override rate, median explaining endpoints, fallback share, worker-seconds per searched turn.
  - **Confirm (Dial 6, only after a pass):** first N sealed 4p1d deals; the W512 120M nets of seeds 20, 21 and 23 (checkpoint 37500), scored with test seeds 0, 1 and 2 respectively; same field, sampler, top 3 and cutoff, each paired against its own net as the greedy specialist. N = ⌈(2.8 · σ / δ)²⌉, σ the Dial 5 per-deal SD and δ the Dial 5 point (80% power, as at M1), N ≥ 200. Pass: CI low > 0 on the per-deal gap averaged over the 3 nets; each net's mean ± spread reported. Probe, ETA and Nate's yes before launch.
- **Alternatives:** Cutoffs 20 and 25 (failed tuning). S 400 from the start (Nate's 2026-12-14 S 200 decision). Confirm on the M4 W1024 300M nets, seeds 0–2 (rejected: the sampler was tuned with a W512 field; a W1024 field is untested and would need re-tuning first).
- **Rationale:** Check A paid +0.034 [+0.011, +0.055] at ≤ 15 with keep_true 0.5 guesses. The tuned sampler reaches p_eq 0.576 there, so a gain of that size is plausible. Only the paired eval says whether it holds. Confirming on the nets the search was built and tuned on keeps the tuning valid; M4 found W512 and W1024 no different at 300M.
- **⚑ §2 note:** the chains and the playouts assume the field is exactly the ε 0.25 specialist (cutoff-dial entry); any gain is against that field only.
- **Before shipping (not part of this claim):** a pass does not cover the site's W1024 net. A dev check of the search on the W1024 dev net (seed 20, 300M) comes before specialist v2 goes on stackerbot.org.
- **Revisit if:** the probe's ETA for 200 deals exceeds 4 h of teapot wall time (then reopen speedup 1d before launching).

## 2026-12-19 — Finding: the honest late MCMC search beats the specialist on dev deals (Dial 5 passes)
- **Run (as pre-registered 2026-12-19):** 200 dev deals seed 41, ε 0.25 field, top 3, cutoff 15, 16 chains × 200 steps, BASE_RUN checkpoint 37500; teapot, commit fdb9f5d, 19:08–20:34 PST (1 h 27 min against an ETA of 1–1¼ h; the 150 s probe undercounted long turns, 57 s vs 111 worker-seconds per searched turn). Files: results/specialist_explore/oracle_cheating_search/{summary,per_deal}_late-u15_mcmc-c16-s200_field-eps0.25_seed41.*, honest_curve_k16_field-eps0.25.png.
- **Numbers:** gap +0.044 [+0.018, +0.071] points per hand; 1,873 searched turns, override rate 10.8%; median explaining endpoints 16 of 16, fallback 2.5%; per-deal SD 0.188 (55 of 200 deals differ).
- **Reading by the pre-registered rule:** CI low +0.018 > 0 → pass. Dial 6 goes to Nate as a separate approval. Confirm N = ⌈(2.8 · 0.188 / 0.044)²⌉ = 146 → 200 (floor).
- **Caveats:** dev diagnostic, no claim. The gain is against the exact ε 0.25 field (⚑ §2 note). The plot puts the run at its tuning p_eq (seed 40) beside seed-22 runs; read by eye only.

## 2026-12-20 — Finding: the honest late MCMC search beats the specialist on sealed deals (Dial 6 confirm passes)
- **Runs (as pre-registered 2026-12-19):** first 200 sealed 4p1d deals; W512 120M nets (checkpoint 37500) of seeds 20, 21 and 23, each playing every role, at test seeds 0, 1 and 2; ε 0.25 field, top 3, cutoff 15, 16 chains × 200 steps; teapot, clean commit 70a7fab, 21:16–01:26 PST (4 h 10 min against an ETA of 4 h 20 min). Files: results/specialist_levers/mcmc_search_confirm/ (per-run summaries and per-deal CSVs; confirm_report.{json,csv,png} from scripts/oracle_arms/confirm_report.py).
- **Numbers (points per hand, 95% deal-bootstrap CI):** net 20 +0.021 [−0.004, +0.046]; net 21 +0.030 [+0.009, +0.051]; net 23 +0.063 [+0.039, +0.086]. **Pooled per deal over the 3 nets +0.038 [+0.025, +0.051].** Mean ± SD over nets +0.038 ± 0.022. Override rate 8.8–10.8%; fallback to uniform guesses 2.4–2.8%.
- **Reading by the pre-registered rule:** pooled CI low +0.025 > 0 → pass. Dev predicted +0.044 [+0.018, +0.071] (seed 41).
- **Claim:** an honest top-3 search at ≤ 15 unseen cards, with MCMC guesses under the field's own policy, scores about +0.04 points per hand (about 5% of a seat's fair 0.75) more than the greedy specialist, against the ε 0.25 specialist field.
- **Limits:** the gain is against the exact ε 0.25 self-field (⚑ §2 note); its size varies by net (0.02 to 0.06), and the pooled CI covers deals, not nets; the site's W1024 net is not covered (shipping check required, 2026-12-19 pre-registration).

## 2026-12-20 — Shipping check targets the net the site runs (amends the 2026-12-19 pre-registration)
- **Decision (Nate):** the dev check of the honest late MCMC search before it goes on stackerbot.org uses the net the site serves as specialist-v0.1 (web/models.json): `4p1d_dmc_teapot_a24_u37500_seed23_width1024-adam-lr3e-4`, checkpoint 37500 (W1024, 120M), not the W1024 seed-20 300M net named on 2026-12-19. Dev deals only, as before.
- **Rationale:** the check asks whether the search helps the net that will actually play on the site; the 12-19 entry named a net the site does not run.
- **Revisit if:** v2 ships on a different net; the check then follows that net.

## 2026-12-20 — Finding (diagnostic, not evidence): people leave the specialist's top 3 often enough to rule out the true deal for most late searches
- **Run:** scripts/site_play/run_top3_coverage.py; results/specialist_levers/top3_coverage/. 7,446 anonymized 4p1d site hands (all replay in the Python engine, 0 errors), 80,456 human choices, 75 people; heuristic, greedy, W512 and v0.1 in all seats of 200 dev deals (seed 22). Each choice ranked by W512 (BASE_RUN) and v0.1.
- **Numbers (ranked by W512):** outside the top 3: humans 14.6% (41 regular players: median 15.2%, range 10.6–20.7%), heuristic 20.0%, greedy 25.2%, v0.1 7.4%. Seat-hands with a move outside the top 3 before late (≤ 15 cards in other seats): humans 53%, heuristic 67%, greedy 96%, v0.1 32%. v0.1's ranking gives nearly the same numbers.
- **Reading:** under the hard top-3 likelihood, one such move makes the true deal impossible for the guesser; with three independent human rivals, about 1 − 0.47³ ≈ 90% of late searches would have it ruled out (estimate; seats are not fully independent, and late misses are not counted). Ruled out is not the same as fallback: the eval 2 heuristic probe saw 67% full fallback where this estimate predicts ≈ 96% ruled out, so the rest searched on deals that exclude the truth.
- **Limits:** diagnostic only (decision log 2026-12-05); site players mostly faced v0.1 bots; counts rule-outs, not their cost in points (eval 2 measures that).

## 2026-12-20 — Next guesser change: a soft play model (softmax over Q with a temperature); per-rival adaptation as the backup
- **Decision (Nate):** after eval 2 reports, the honest search's guesser replaces the hard top-3 / ε play model with a soft one: P(move | guessed hand) ∝ exp(Q(move) / T) over every legal move, so no move is ever impossible and a well-ranked move stays likelier. T is tuned; the plan (what T is tuned against, the field mix, the dev eval) is written and agreed before any build. If it does not do what we want, the primary backup is per-rival adaptation (each rival's own looseness estimated from its earlier moves).
- **Alternatives:** keep the hard top-3 model (rules out the true deal in about half of human seat-hands, decision log 2026-12-20 diagnostic Finding); a floor on the top-3 model (simpler, but every off-top-3 move gets the same weight); a play model fitted to site players' rank shares (needs a decision on using site data to build models); a learned belief net (largest build; kept for later).
- **Rationale:** the diagnostic shows people play near the specialist (54% top move) but leave its top 3 on 15% of choices, and one such move zeroes the true deal. A softmax keeps the information in the ranking and removes the zero; T is one knob to tune. Correction 2026-12-20 (library check): Rebstock et al. 2019 do not soften (no smoothing, temperature or floor); their play model is a learned softmax policy trained on human games, so it gives every move some probability, and the MCMC sampler of Solinas et al. 2023 §5.3 assumes such a full-support policy. A full-support play model is the standard; a tuned temperature is this project's choice.
- **Revisit if:** eval 2 changes the picture, or the tuned soft model does not beat the hard one on guess quality against a mixed field.

## 2026-12-20 — Finding (dev, not gating): against fields it does not model, the honest late search mostly falls back to uniform guesses and its gain shrinks to about 0
- **Runs (eval 2):** dev seed 41, the same search as Dial 5 (cutoff 15, top 3, 16 chains × 200 steps, chains assume the ε 0.25 specialist); `--field heuristic` 200 deals, `--field styles` (M3 styles table: heuristic, greedy, 60M seed-20 net; 12 games per deal) 100 deals; teapot, clean commit c5a7a75, 15:47–18:47 PST. Plot and table: results/specialist_explore/oracle_cheating_search/field_robustness_late-u15_mcmc-c16-s200_seed41.{png,csv} (scripts/oracle_arms/plot_field_robustness.py).
- **Numbers (points per hand, 95% deal-bootstrap CI; fallback = searched turns with no explaining deal):** ε 0.25 field (Dial 5) +0.044 [+0.018, +0.071], fallback 2.5%; heuristic +0.004 [−0.006, +0.015], fallback 72% (576 searched turns, overrides 12.3%); styles +0.014 [−0.001, +0.028], fallback 86% (2,000 searched turns, overrides 15.1%).
- **Reading:** no harm shown on either field (both CI lows within 0.01 of 0), and no clear gain: when the guesser's model of the rivals is wrong it mostly finds no deal that explains their moves and searches over uniform guesses, which keep little of the gain. Matches the top-3 diagnostic (heuristic: 67% of seat-hands off the top 3 before late).
- **Meaning:** the confirmed gain is against the modelled field; against people (53% of seat-hands off the top 3) expect a gain near 0 with the hard top-3 model. Supports the softmax play model decided today.

## 2026-12-20 — Plan: softmax play model (S1–S4), pre-registered tuning and dev-eval rules
- **Decision (Nate):** the guesser's play model becomes P(move | guessed hand) ∝ exp(Q(move) / T) over every legal move (Q from the W512 BASE_RUN net, in points). One shared T (the field is unknown at play time; per-rival T is the backup).
  - **S1:** `soft` play model beside the hard top-3 one, in log space; the hard model stays the default so every earlier result replays.
  - **S2:** fit T per field by maximum likelihood of the field's actual moves under their true hands (dev deals seed 22): ε 0.25 specialist, heuristic, v0.1, styles mix; site humans as a readout only (decision log 2026-12-05 use; the human T does not choose T).
  - **S3 tuning (pre-registered):** sampler p_eq at ≤ 15 unseen, 16 chains × 200 steps, on a mixed field (ε 0.25 specialist, heuristic, v0.1, equal shares) at T*/2, T*, 2T* (T* = the mixed-field fit from S2), and the hard top-3 model on the same deals. T chosen = best pooled p_eq. The soft model goes on to S4 only if its p_eq beats the hard model's on the mixed field (paired CI low > 0) and is not below the hard model's on the ε 0.25 field by more than its CI.
  - **S4 dev eval (pre-registered):** Dial 5 settings (seed 41, cutoff 15, top 3, 16 × 200) with the chosen T against three fields: ε 0.25 specialist (200 deals), heuristic (200), styles table (100, held out of tuning). Pass: heuristic and styles gap CI lows > 0, and the ε 0.25 gap not below the hard model's +0.044 by more than its CI. Not a claim: a pass leads to a pre-registered sealed confirm.
  - S3 and S4 run back to back on teapot; S4 reads the T S3's rule picks, with no hand step between.
- **Rationale:** decision log 2026-12-20 (diagnostic and eval 2 Findings): the hard model rules out the true deal for most late searches against people and heuristic, and the gain falls to about 0. Fitting T first is minutes and shows whether one T fits every field (if not, the backup is per-rival T).
- **Revisit if:** the fitted T differs by more than 2× across fields (one shared T then cannot fit them all), or S3 fails its rule.


## 2026-12-21 — Finding (dev, not gating): S3 fails its pre-registered rule; the soft guesser is much better on the mixed table and much worse on the ε 0.25 field (S4 not run)
- **Runs:** scripts/oracle_arms/run_weighted_guess.py on teapot, clean commit 8123977, driver scratch/soft_overnight.sh, 2026-12-20 21:35–23:40 PST. Mixed table (`--field mixed`: W512 searcher seat, ε 0.25 / heuristic / v0.1 rivals rotating, snapshots at the searcher only): 256 dev deals seed 40, 404 searcher decisions at ≤ 15 unseen, 16 chains × 200 steps; hard top-3, soft T 0.063 / 0.126 / 0.252. ε 0.25 field: soft T 0.063 on the 64 deals of the 2026-12-14 hard tuning run (542 decisions, the same ones). Reports: scripts/oracle_arms/soft_tuning_report.py → results/specialist_levers/soft_play_model/s3_choice.json, s3_decision.json; plot scripts/oracle_arms/plot_soft_tuning.py → s3_p_eq.{csv,png}.
- **Numbers (p_eq at ≤ 15 unseen, 95% deal-bootstrap CI):** mixed table: hard 0.096 [0.058, 0.139] (ESS 0 on 66% of decisions), soft T 0.063 0.271, T 0.126 0.256, T 0.252 0.184; chosen T 0.063, soft − hard +0.174 [+0.123, +0.227] → (a) holds. ε 0.25 field: hard 0.576, soft 0.329, soft − hard −0.246 [−0.300, −0.196] → (b) fails. S3 fails; S4 was not run.
- **Reading:** on the mixed table the hard model rules out the true deal for most decisions and soft, which never does, guesses about 3× better. On the ε 0.25 field "never outside the top 3" is exactly true, and the hard model uses it to discard wrong deals; soft at a low T instead expects the top move and marks the true deal down whenever a rival took its 2nd or 3rd choice. Lower T was better on the mixed table, and the chosen T is the bottom of the tried grid.
- **Meaning:** one shared softmax T does not pass as pre-registered. Next step not yet decided (per-rival adaptation is the logged backup).

## 2026-12-21 — Soft guesser gated on site-like fields; the ε 0.25 field becomes a readout (amends the 2026-12-20 S3/S4 pre-registration, after S3)
- **Decision (Nate):** the soft play model (shared T 0.063, chosen by S3) goes on to S4. The gate is the fields that stand in for the site's players: S4 passes if the soft search's gain over the specialist has CI low > 0 on both the heuristic field and the styles table (held out of tuning). S3 rule (b) and S4's ε 0.25 condition are dropped as gates; the ε 0.25 field stays in S4 as a readout (soft gain and soft − hard), reported in full.
- **Alternatives:** keep the rules as written (soft stops at S3); a two-type guesser (each rival a 50/50 blend of strict top-3 and softmax, inferred per guessed deal; its strict half pays off only against the ε 0.25 bot).
- **Rationale:** the ε 0.25 specialist is the guesser's own model of the rivals and plays nowhere on stackerbot.org; humans (53% of seat-hands off the top 3) and v0.1 (32%) do not play that way, and the chosen T 0.063 is close to v0.1's own fitted T 0.068. A gate on the ε field rewards a guesser for assuming every rival plays like the net. Dial 5 / Dial 6 stay valid as the ceiling test (search works when its rival model is right) but are not the shipping target.
- **Limits:** this change was made after seeing S3, so it is a post-hoc choice, recorded as such. A soft-model claim needs its own pre-registered sealed confirm; the Dial 6 confirm was for the hard model.
- **Revisit if:** the S4 readout shows the soft search loses points against the ε 0.25 field large enough to matter against v0.1-like bots on the site.

## 2026-12-21 — Finding (dev, not gating): S4 fails; the soft guesser gives no clear gain on heuristic or styles, and no measurable change against the hard one
- **Runs:** soft search at T 0.063, cutoff 15, top 3, 16 chains × 200 steps, dev seed 41, teapot, clean commit 2039e45, 2026-12-21 08:53–13:07 PST; each field paired by deal with the hard search (Dial 5, eval 2). Report: scripts/oracle_arms/soft_eval_report.py → results/specialist_levers/soft_play_model/s4_report.{json,png}.
- **Numbers (points per hand, 95% deal-bootstrap CI):** heuristic (gate, 200 deals) soft −0.0025 [−0.0138, +0.0088], soft − hard −0.0063 [−0.0163, +0.0037]; styles (gate, 100 deals) soft +0.0133 [−0.0008, +0.0267], soft − hard −0.0008 [−0.0167, +0.0142]; ε 0.25 (readout, 200 deals) soft +0.0413 [+0.0187, +0.0650], soft − hard −0.0025 [−0.0275, +0.0225].
- **Reading:** both gate CI lows are below 0, so S4 fails under the 2026-12-21 rule. Negative result kept; no sealed confirm for the soft guesser. The soft − hard CIs are wide, so a small difference either way is not ruled out.
- **Not measured:** guess quality (p_eq) on the heuristic-only and styles fields. S3's p_eq gain was on the mixed table.

## 2026-12-21 — Finding (dev, not gating): with true hands, late search gains clearly on styles and little on heuristic
- **Question:** did S4 fail because the guesses are poor, or because knowing the cards does not help at cutoff 15 against these fields?
- **Runs:** CheatingSearchAgent (sees every hand, no guesser, so one run serves soft and hard), cutoff 15, top 3, dev seed 41, the same deals as S4; teapot, clean commit 2039e45, about 15 s per field. `run_cheating_search.py --search-cutoff 15 --field-epsilon 0.25 --seed 41 --field {heuristic,styles,noisy}`; files results/specialist_explore/oracle_cheating_search/{summary,per_deal}_late-u15_field-*_seed41.*. Differences paired by deal with read_gaps and paired_differences of soft_eval_report.py and the usual bootstrap_ci.
- **Numbers (points per hand, 95% deal-bootstrap CI):**
  - heuristic (200 deals): true hands +0.0075 [+0.0000, +0.0163]; minus hard +0.0037 [−0.0050, +0.0125]; minus soft +0.0100 [+0.0000, +0.0213].
  - styles (100 deals): true hands +0.0383 [+0.0258, +0.0517]; minus hard +0.0242 [+0.0100, +0.0383]; minus soft +0.0250 [+0.0108, +0.0400].
  - ε 0.25 (200 deals, readout): true hands +0.0550 [+0.0338, +0.0788]; minus hard +0.0112 [−0.0075, +0.0300]; minus soft +0.0138 [−0.0075, +0.0350].
- **Reading:** on styles, better hand guesses are worth about +0.025, with the playouts still assuming the specialist in every seat. On heuristic there is little to win at this cutoff even with perfect guesses (search gets about 0.7 turns per game there, against 1.7 on styles and 2.3 on ε 0.25), and true hands themselves do not clear the S4 gate (CI low 0.0000), so 200 deals of heuristic was a gate that a good guesser would probably also fail.
- **Not claimed:** that playouts with the right rival model would add nothing; this run holds the playout model fixed.
- **Next:** not decided; to be reassessed with Nate.

## 2026-12-21 — Finding (dev, not gating): on styles, late search needs hand guesses of about 0.5 quality; the hard and soft guessers do no better than random guesses
- **Question:** how good must the hand guesses be for late search to gain on the styles table?
- **Runs:** HonestSearchAgent, k 16 guesses, keep_true 0 / 0.25 / 0.5 / 0.75, cutoff 15, top 3, styles table, 100 dev deals seed 41 (the S4 deals); teapot, clean commit 2039e45, about 90 s each. `run_cheating_search.py --search-cutoff 15 --field-epsilon 0.25 --seed 41 --field styles --deals 100 --samples 16 --keep-true p`; files results/specialist_explore/oracle_cheating_search/{summary,per_deal}_late-u15_honest-k16-p*_field-styles_seed41.*. Differences paired by deal with read_gaps and paired_differences of soft_eval_report.py and bootstrap_ci. The keep_true 0 run was added after the other three were read, as their baseline.
- **Numbers (points per hand, 95% deal-bootstrap CI; gain over the specialist, then minus keep_true 0):** 0: +0.016 [−0.001, +0.033]; 0.25: +0.025 [+0.008, +0.042], +0.009 [−0.003, +0.022]; 0.5: +0.037 [+0.022, +0.053], +0.021 [+0.008, +0.033]; 0.75: +0.042 [+0.026, +0.058], +0.026 [+0.011, +0.041]; true hands: +0.038 [+0.026, +0.052], +0.023 [+0.008, +0.038]. Random guesses (keep_true 0) minus hard +0.002 [−0.012, +0.015], minus soft +0.003 [−0.012, +0.018].
- **Reading:** 0.5 is clearly better than random guesses and 0.25 is not shown to be; above 0.5 no further gain is detectable. The hard and soft guessers' small gains on styles are what random guesses give.
- **Limits:** one dev seed, 100 deals. keep_true sets quality card by card; a real guesser at the same p_eq can make different mistakes. p_eq on styles has not been measured for any guesser.
- **Next (Nate):** plan a guesser that knows each rival's own play model. Step 1 measures its p_eq on styles when told each rival's style; detecting the style from the moves is step 2, only if step 1 passes.

## 2026-12-21 — Plan: blended-style guesser, an extension of the search exploration (pre-set reading rule)
- **Decision (Nate):** test a guesser that models every rival with one representative playstyle. The blend averages, for each rival move, the chance that the heuristic, greedy and the 60M net each make it with the guessed cards. Each bot also has a small slip chance spread over its other legal moves. This replaces the two-step plan in the Finding above: no style detection during a game.
  - **Guessers on the same deals:** the blend (the candidate); a guesser told which bot sits in each seat (yardstick only, never shipped); the hard top-3 and soft T 0.063 guessers.
  - **Slip tuning:** 0.01 / 0.05 / 0.2, styles table, 64 dev deals seed 40, 16 chains × 200 steps, ≤ 15 unseen. The blend and the yardstick each take their own best pooled p_eq.
  - **Reading:** p_eq at ≤ 15 unseen on 256 fresh dev deals seed 42, plus the blend and the yardstick again at 400 steps. "Reaches 0.5" = 95% deal-bootstrap CI low ≥ 0.5. "Misses" = CI high < 0.5 at 200 and at 400 steps.
  - **Rule:** blend reaches 0.5 → paired points eval, planned separately. Blend misses and yardstick reaches → one style is too blurry; decide with Nate. Both miss → guesser work stops, kept as a negative result. Anything else → decide with Nate.
- **Alternatives:** per-rival style detection (few moves per rival to judge from, and people match no bot on a fixed list); the soft specialist (one style already, tried at three temperatures: p_eq 0.27 / 0.26 / 0.18 on the mixed table); one model trained on site players' moves (needs a decision on using site data to build models, 2026-12-05).
- **Rationale:** the 0.5 bar comes from the guess-quality sweep on styles. The soft guesser changed how certain the one style is, not whose play it is based on. The slip chance keeps every legal move possible, as the MCMC sampler needs.
- **Reference:** Rebstock et al. 2019 use one policy trained on human games to model every rival, so a single shared model has precedent; Solinas et al. 2023 §5.3 assume "a joint policy π with full support at all infostates". Library: `rebstock-2019-policy-based-inference.md`, `solinas-2023-history-filtering.md`. Searched for a direct comparison of one shared model against per-rival models, and for averaging bots with a slip chance — nothing found; those are this project's choices.
- **Limits:** the blend is made of the exact bots at the table, so a pass is optimistic and says nothing about people. The heuristic estimates some odds with random draws; the guesser asks it with a fixed seed, so it can differ from the move really made, and the slip covers that.
- **Revisit if:** the blend passes, or site data is opened for building models.

## 2026-12-21 — Guesser work stops; next is a spot-finding check, then an ExIt arm and a match-aware arm (order and gates)
- **Decision (Nate):** the hand-guesser work ends here, by choice. The seed-42 reading run of the blended guesser (Plan entry above) is not run, so its pre-set rule is never read: this is **not** a "blend misses" result. The confirmed +0.038 [+0.025, +0.051] of the late search (2026-12-20 Finding) stands. The next work moves search gains into the net by training (expert iteration, ExIt), in this order:
  1. **Spot-finding check (the main net is not trained).** Over many ordinary decisions, play out the net's top 3 moves on the same real deal, with playout players seeing only their own view. Train a small model, on visible inputs only, to say where the 2nd or 3rd choice is better. On new deals, switch moves where it says to and measure the points gained. No gain → no ExIt training run. Gain → those spots focus the ExIt arm.
  2. **ExIt arm, only if 1 passes.** Fine-tune the W512 net on the playout scores, against the same starting net given equal extra compute of normal self-play. Pass rule set before the run: beats that control without losing to it on heuristic, the styles table or the strong nets.
  3. **Match-aware arm, whatever 1 and 2 say.** Separate arm, same starting net and extra compute: score as an input, match-win reward, match-level eval, read at several checkpoints to see whether it helps over time.
  4. **Combine the two only if both win.**
  - This settles `pa-s3-decision`: no aux owner head (2026-12-11), match-aware built, ExIt added behind the check. If ExIt fails, we accept being near this setup's limit and choose between longer training, match-aware play and the generalist.
- **Alternatives:** finish the blended-guesser reading run; put the search on the site as it is; train against a mix of styles (the heuristic-chair arm tried one version and lost to styles and the strong nets); near-best exploration, i.e. a random 2nd or 3rd choice instead of a random move (forgone 2026-11-28: same idea with a noisier signal, since the moves are not compared on one deal).
- **Rationale:** the blend is made of the exact bots at the table, so a pass would say nothing about people, who leave the net's top 3 on 15% of choices. ExIt needs no guesser: one deal's answer is partly luck, but averaged over many training deals the net learns the best move given what it can see. It also avoids the live-search cost on the site (rough estimate: 50–100× too slow today). The check comes first because no error cell has been found and no tested one-move change was worth more than about 0.015 points per hand, so the gain may be small or zero. My guess for ExIt is +0.01 to +0.03, unsourced.
- **Reference:** Tesauro & Galperin 1996 (rollouts to improve a policy; library `tesauro-1996-online-policy-improvement-rollouts.md`). Trudeau & Bowling 2023, Go-Exploit (restart self-play from uniformly sampled saved states; library `trudeau-2023-go-exploit-search-control.md`). Tsai et al. 2026, Regret-Guided Search Control (restart from states a learned ranking marks as misjudged; library `tsai-2026-regret-guided-search-control.md`). Both read and shelved later on 2026-12-21; both use perfect-information games. Our exact version (same-deal playouts, spots picked from visible inputs, hidden cards) was not found; it is this project's hypothesis.
- **Limits:** the largest gaps between predicted and actual points are often luck, so spots are chosen only from what the seat can see, never from hidden cards or one deal's outcome, and scored on held-out deals. Still open, for the stage plan: which rivals to play against (Claude leans ε 0.25, where the search gain is confirmed), how playout rivals behave, sample size, budget and pass rule.
- **Revisit if:** the check shows no gain, or site data is opened for building models (then a guesser fitted to people is a new question).

## 2026-12-21 — The check becomes a mistake replay (`mistake_replay`), on v0.1; reading rule set before any run
- **Decision (Nate):** replaces item 1 of the entry above (the spot-finding check with a small model). Stage plan: `docs/stage-plans/mistake_replay.md`.
  - **Method:** flag choices where the net's 2nd or 3rd move beat its top move on the real deal, plus a weighted sample of the other choices. Freeze each position, re-deal the unseen cards many times in line with the rivals' past moves, and replay the top 3. Half the re-deals pick the move; the other half measure its gain.
  - **Tested net:** the site's v0.1 (W1024, seed 23, 120M), not W512 as items 2 and 3 above say. A mistake belongs to one net, so the ExIt arm and the match-aware arm (same starting net) now start from v0.1. Cost: about 2.5x the W512 training time.
  - **Rivals:** two home tables (v0.1 with its siblings, seeds 20 and 21; the styles table) find and measure mistakes. Two held-out fields (the three older strong nets; the ε 0.25 W512 field) only finish the hands, to show whether the style of play matters.
  - **Scope:** the whole hand, reported as early, middle and late. A position that cannot be re-dealt reliably counts as "can't tell", never as luck.
  - **Bar:** 0.015 points per hand on the average of the two home tables, and no table may lose.
- **Reading rule (main number: recoverable points per hand, average of the home tables, 95% deal-bootstrap CI):**

  | Reading | Condition | Next |
  |---|---|---|
  | **Gain** | CI low > 0, CI high ≥ 0.015, and no table has CI high < 0 | Plan the ExIt arm |
  | **Style-specific** | As Gain, but a table has CI high < 0 | Nate decides |
  | **No gain** | CI high < 0.015, and ≥ 80% of choices (by weight) readable | No ExIt run |
  | **No gain where we could look** | CI high < 0.015, under 80% readable | Nate decides |
  | **Unclear** | CI low ≤ 0 and CI high ≥ 0.015 | Nate decides; no adding deals to the same reading |

  The pilot (dev seed 43, about 200 positions) sets the number of re-deals and of deals for the main run (dev seed 44). Nothing is read unless, on random readable positions, the top move's average re-dealt score matches its real-deal score within the 95% CI.
- **Alternatives:** the small model on visible inputs, comparing three input sets (planned earlier the same day, dropped: the re-deal average already gives the best move for what the seat can see). Replaying the same hidden cards against new rivals (dropped: the luck is mostly in the hidden cards, so a lucky layout would stick). Late game only (kept as a fallback if the main run costs too much).
- **Rationale:** one miss cannot be told apart from bad luck; the same miss across many possible deals can. Picking and measuring on separate re-deals keeps luck from counting as gain.
- **Reference:** Tesauro & Galperin 1996 (rollouts of a fixed policy to judge candidate moves; perfect information; library `tesauro-1996-online-policy-improvement-rollouts.md`). Rebstock et al. 2019 §III (weighting deals by the odds of the observed moves is exact when the rivals' policy is known; `rebstock-2019-policy-based-inference.md`). Solinas et al. 2023 §2.3 (sampling deals that fit the history; `solinas-2023-history-filtering.md`). Combining them to audit a net's mistakes in a shedding game is this project's extension; no direct precedent found.
- **Limits:** the re-dealing knows exactly who the rivals are and v0.1 does not, so the result can overstate what ExIt could learn. Mistakes are tested one at a time, so their sum is approximate. The sampler had not settled above 15 unseen cards (2026-12-14 Finding), so mid-hand coverage may be thin.
- **Revisit if:** the pilot fails its real-deal check, under 80% of choices are readable, or the main run costs too much.

## 2026-12-21 — Only exact matches are kept when a position is re-dealt (`mistake_replay`)
- **Decision (Nate):** a re-dealt hand counts only if every rival's bot would have made every move it made in the real game. The slip of 0.01 is used only so the sampler can move between deals; deals that need a slip are dropped.
- **Alternatives:** keep every deal the sampler ends on, with slips counted as unlikely but possible.
- **Rationale:** the bots at these tables never slip. A deal where a bot would have played differently could not have led to this position.
- **Reference:** Solinas et al. 2023 §2.2, Def. 1 (a history the policies could not have reached is not a valid sample; library `solinas-2023-history-filtering.md`).
- **Limits:** forced turns are not scored, so two valid deals can differ by about 1% in weight for each extra scored choice. The heuristic estimates some odds with random draws and is asked with a fixed seed, so a valid deal can sometimes be dropped.
- **Revisit if:** the pilot finds too few exact matches, or the heuristic drops many valid deals.

## 2026-12-21 — When a re-dealt position counts as readable, and how its gain is measured (`mistake_replay`)
- **Decision (Nate):**
  - **Readable:** at least 75% of the sampling chains give 4 or more matching deals, and for each other move's gain over the net's move, split R-hat is at most 1.1. Split R-hat compares how much the chains (each cut in half) differ from one another with how much they vary inside; 1 means they agree.
  - **No second, longer run per position.** The first-half against second-half comparison inside split R-hat replaces "a longer sampling run gives the same answer". The pilot still checks that doubling the re-deals does not raise the gain.
  - **"No table may lose" covers all four tables**, the two held-out ones included.
- **Alternatives:** the standard limit of 1.01; nested R-hat, made for many short chains; a second, longer run at every position (about doubles the cost); only the two home tables in the no-loss rule.
- **Rationale:** a chain here gives about 8 deals, too few to reach 1.01 even when it is healthy. The held-out tables are there to show a switch that only works against one style, so they must be able to block a plain "gain".
- **Reference:** Vehtari et al. 2021 §§2, 3.1 (split R-hat; advises 1.01 and warns that 1.1 can pass before convergence; library `vehtari-2021-rank-normalized-rhat.md`). Margossian et al. 2024 §1.1 (short chains cannot reach 1.01 even when their pooled average is accurate; `margossian-2024-nested-rhat.md`). van Hasselt 2010 §2.2 (one half picks and the other scores: on average never above the true best; `van-hasselt-2010-double-q-learning.md`). The 1.1 limit, the 75% and 4-deal minimums, and splitting by whole chains are this project's choices.
- **Limits:** 1.1 is looser than standard practice, and with so few deals per chain it often misses a chain that is only moderately stuck (quick simulation, no committed script). The real-deal check on the pilot is the stronger guard. With 4 to 6 deals per chain it also rejects some healthy positions. The split-half gain can understate the true gain, which leans toward "no gain".
- **Revisit if:** the pilot fails its real-deal check, many positions are unreadable, or the gain still rises when the re-deals double.

## 2026-12-21 — Three ways to warm up a re-deal chain, and the rule for picking one (`mistake_replay`)
- **Decision (Nate):** test `tighten`, `best-start` and `aimed` against `plain`, each changing only the 200-swap warm-up (stage plan `mistake_replay`, "Warm-up arms"). All saved deals are still drawn with plain swaps at slip 0.01.
  - **Pass rule, set before the run:** the weighted share of chains with 4 or more matching deals, arm minus `plain`, has a 95% CI (over deals) above 0. The passing arm with the highest usable share becomes the pilot's warm-up. If none passes, keep `plain` and Nate decides.
  - **Only match counts are read,** never gains, so the choice cannot favor a wanted result.
  - **`aimed` was changed before it was built:** it moves a card the bot would have played, not any card of that rival. A plain swap already touches a given rival about 2 times in 3, but a given card only about 7% of the time with 27 unseen.
- **Alternatives:** four times the warm-up swaps (70% to 76% usable in a 12-deal probe, about 1.6 times the run time); starting from the real deal (would repeat the luck this check removes).
- **Rationale:** most chains gave 8 matching deals of 8, or none, so the problem is chains that get stuck, not chains that are too short.
- **Reference:** Neal 1998 (starting loose and tightening; library `neal-1998-annealed-importance-sampling.md`). Wei et al. 2004 (mixing aimed and random moves; library `wei-2004-samplesat.md`). Keeping the usual accept rule for aimed swaps is this project's version.
- **Outcome (2026-12-22):** `aimed` passed, +0.047 [+0.003, +0.092], with 66% usable against 54%. It becomes the pilot's warm-up (lab notebook 2026-12-22).
- **Limits:** a narrow pass, with three arms tried and no correction. More matching deals does not prove the right mix of deals; the pilot's real-deal check tests that.
- **Revisit if:** the pilot fails its real-deal check, or mid-hand coverage has to rise for the main run.

## 2026-12-22 — The main run re-deals with the joint warm-up, although it missed its rule (`mistake_replay`)
- **Decision (Nate):** the main run (dev seed 44) uses `best-start-aimed`: each chain starts from the best of 50 random deals, makes 100 swaps, about half of them aimed, then 50 plain ones. This overrides the rule agreed earlier the same day, which said to keep `aimed` unless the gain's 95% CI was above 0.
- **What the rule said:** on 72 dev deals (seed 46), the weighted share of chains with 4 or more matching deals was +0.041 [−0.003, +0.087] over `aimed`, with 71% usable against 63%. The joint arm **missed**, and that result stands.
- **Alternatives:** keep `aimed`, as the rule says; more work on the search before the main run.
- **Rationale:** this picks a tool, it does not claim the joint arm is better. The estimate favors it, it took about 6% longer, and it passed the same correctness checks. Only match counts were read, never gains, so the choice cannot tilt the main result. Made before any seed-44 deal was run.
- **Reference:** as in the 2026-12-21 warm-up entry (Neal 1998, Wei et al. 2004). Joining the two is this project's version.
- **Limits:** changing a rule after seeing its result is a weaker process than keeping it. The middle of the hand barely moved (38% to 41% usable), so a plain "no gain", which needs 80% readable, is still unlikely. The pilot sized the main run and checked the re-deals with `aimed`, so both need repeating with the joint arm.
- **Revisit if:** the main run fails its real-deal check.

## 2026-12-22 — The main run is read in two steps, flagged choices first (`mistake_replay`)
- **Decision (Nate):** set before any seed-44 deal is run. Full table in the stage plan, "Main run in two steps".
  - **Step 1:** 456 deals, reading only the flagged choices (the 2nd or 3rd move beat the top one on the real deal). It can say Gain, which stops the run, or go on. It cannot say "no gain".
  - **Step 2:** the same run carried on to 1,539 deals, reading every choice by the 2026-12-21 rule.
  - **Gain needs a 97.5% CI above 0 at each step.** The 0.015 bar and the "no table loses" check keep the 95% CI. The real-deal check comes first at both steps, on all choices.
- **Alternatives:** one run of 1,539 deals and one look (simpler, about three times the time before any answer); more search work first (four warm-ups barely moved the middle of the hand).
- **Rationale:** in the pilot the flagged choices gave +0.035 [+0.013, +0.064] and the unflagged sample −0.007 [−0.049, +0.037]. That was noticed after the pilot was read, so it is tested here on new deals.
- **Reference:** none for the split into flagged and unflagged (judgment call). Two looks at 2.5% each is the Bonferroni bound: the chance of at least one false alarm is at most the sum of the two.
- **Limits:** two large mistakes gave about half of the pilot's flagged gain. A step 1 Gain says the flagged mistakes are worth fixing, not how large the gain is over the whole hand. The sizes use the pilot's spread, measured with `aimed`.
- **Revisit if:** the real-deal check fails.

## 2026-12-22 — Check A: re-deal without knowing the rivals, before any ExIt plan (`mistake_replay`)
- **Decision (Nate):** set before any code or run. Full plan in the stage plan, "Check A".
  - **Change:** every rival is modelled by the same six bots (v0.1, its two siblings, the heuristic, greedy, the 60M net). A re-dealt hand fits if at least one of them would have made each rival move. Its weight is the share of the six that would, multiplied over the moves.
  - **Size:** dev seed 44, the first 228 of step 1's 456 deals, flagged choices only (612).
  - **Reading rule,** on the home-table average in points per hand, unreadable choices adding 0, 95% CI over deals:

  | Result | Next |
  |---|---|
  | CI low > 0, CI high ≥ 0.015, and no table has CI high < 0 | Plan the ExIt arm with these re-deals |
  | CI high < 0.015, and ≥ 80% of the flagged choices readable | No ExIt: the gain needed knowing the rivals |
  | Anything else | Nate decides |

  - **Launch rule:** this check and the bomb check together take at most 12 hours on teapot. If the probes say more, cut this check's deals, to no fewer than 150. If that still does not fit, ask Nate.
- **Alternatives:** plan the ExIt arm now on step 1's gain; drop the heuristic from the six because it is the slow one (the true deal would then be rejected at 23 of 70 flagged styles-table choices, against none with it; exploratory).
- **Rationale:** about two thirds of step 1's gain came from choices where knowing the rivals exactly fixed the outcome. A net at the table does not have that knowledge, so that part may not be learnable.
- **Reference:** Rebstock et al. 2019 §III (one shared policy models every rival; library `rebstock-2019-policy-based-inference.md`). Averaging six bots equally is this project's choice; searched 2026-12-21, nothing found.
- **Limits:** the real bots are among the six, so this is easier than facing people. Flagged choices only, so harm elsewhere is not measured. The deals are step 1's, so this is not a fresh confirmation. Dev deals, one net.
- **Revisit if:** many choices are unreadable, or 150 deals do not fit in the time.

## 2026-12-22 — Check B: does v0.1 waste its bombs? (`bomb_timing`)
- **Decision (Nate):** set before any code or run. Full plan in the stage plan `bomb_timing`.
  - **Test:** play each deal twice, normally and with v0.1 made to hold its bomb until the closest rival, or v0.1 after the bomb, has C cards or fewer. C is 2, 4, 6 or 8, with or without the same limit on breaking up the four: 8 rules.
  - **Hands:** only deals where v0.1's seat holds four of a kind. The best rule is picked on 4,000 (dev seed 47) and scored on 8,000 new ones (dev seed 48).
  - **Reading rule,** on the gain per bomb hand, home-table average, 95% CI over deals:

  | Result | Next |
  |---|---|
  | CI low > 0, average ≥ 0.10, and no table has CI high < 0 | Plan bomb training |
  | CI low > 0, average < 0.10, and no table has CI high < 0 | Real but small: Nate decides |
  | CI includes 0, CI high < 0.10 | Not confirmed against bots: no bomb training |
  | Anything else | Nate decides |

  - **Sanity check:** an "always bomb when you can" rule should lose points. If it does not, "no gain" says little about people.
- **Alternatives:** start bomb training on Nate's observation alone; read it from step 1 of `mistake_replay`, where only 13 flagged choices had a bomb among the top 3; re-deal the unseen cards as `mistake_replay` does.
- **Rationale:** many different deals average out the luck without any re-dealing. A whole-hand rule also counts what holding costs later, which a single choice cannot.
- **Reference:** Li et al. 2021 (same deal played both ways to cut luck; library `li-2021-openholdem-duplicate-poker.md`). van Hasselt 2010 §2.2 (one half picks and the other scores, so picking the best of 8 adds no luck; `van-hasselt-2010-double-q-learning.md`). The four card limits, the 0.10 bar and the sizes are this project's choices.
- **Limits:** all rivals are bots. 0.10 per bomb hand is about 0.0035 per normal hand. Dev deals, one net.
- **Revisit if:** the sanity check fails, or real games against people show the pattern.

## 2026-12-23 — Practice check: does a longer-trained net waste its bombs less? (`bomb_timing`)
- **Decision (Nate):** set before any code or run. Check B read "real but small" (+0.069 per bomb hand, under the 0.10 bar), which left the next step to Nate. Full plan in the stage plan `bomb_timing`, "Practice check".
  - **Test:** waste = points per bomb hand a net gains from Check B's winning rule, "hold until 2, keep the four". Compare one run (W1024, seed 20) at 120M and 300M decisions. Seeds 21 and 23 at 120M show how much waste differs between training runs.
  - **Hands:** 8,000 new bomb hands (dev seed 49), the two home tables, the same hands and rivals for every net.
  - **Reading rule,** first match wins, home-table average, 95% CI over deals. Drop = seed 20's waste at 120M minus its waste at 300M, paired by deal.

  | Result | Next |
  |---|---|
  | 1. 300M's waste: CI high < 0.035 | Longer training mostly fixes it: no bomb training, use the 300M net |
  | 2. Drop: CI low > 0; 300M's waste is under all three 120M nets' (averages); 300M's waste: CI low > 0 | Practice helps, more is needed: plan training with extra bomb hands |
  | 3. Drop: CI low ≤ 0; 300M's waste minus half of seed 20's at 120M: CI low > 0 | Practice alone is not the fix: do not just add bomb hands, look at training against mixed styles |
  | 4. Anything else | Nate decides |

- **Alternatives:** plan bomb training now on Check B's result (Nate's first view); compare only the two seed 20 nets, which could mistake a difference between nets for an effect of practice.
- **Rationale:** v0.1 already made many bomb choices in training, so more of them may not be the fix. Both checkpoints exist, so this costs under an hour, against a full training run.
- **Reference:** Li et al. 2021 (same deal played both ways; library `li-2021-openholdem-duplicate-poker.md`). Agarwal et al. 2021 §3: "Statistical concerns cannot be satisfactorily addressed with few runs" (library `agarwal-2021-rl-statistical-precipice.md`), hence the two extra nets. The 0.035 bar (half of v0.1's waste) is this project's choice.
- **Limits:** the 300M net had 2.5 times the practice at everything, so this is a clue and not proof. One run at 300M. All rivals are bots. The rule was picked for v0.1. Dev deals.
- **Revisit if:** v0.1 on Check B's hands does not reproduce Check B's scores.

## 2026-12-23 — Next step: update the specialist with three training arms (ExIt, match-aware, bomb training)
- **Decision (Nate):** all three arms get built and tested. How to build each one is planned in the next window.

  | Arm | What it trains | Why it is on the list |
  |---|---|---|
  | ExIt | the net's choices, on scores from played-out moves | Check A reads gain: +0.074 [+0.047, +0.105] points per hand on flagged choices, without knowing the rivals exactly |
  | Match-aware | playing for the match, with the score as an input | already planned as its own arm (2026-12-21); its check was inconclusive, 1.39 pp [0.53, 2.38] match-win chance per match held out (2026-12-09) |
  | Bomb training | when to use a bomb | the 300M net still wastes bombs: +0.020 [+0.008, +0.032] per bomb hand, and +0.067 [+0.051, +0.083] against mixed styles, no better than the same run at 120M (+0.068) |

  - **Every arm starts from the 300M net:** W1024, seed 20, 300M decisions (checkpoint 93750). This replaces v0.1 as the starting net in both 2026-12-21 entries. The 300M net is the current standard, and the log was never updated. Test seeds 0–2 stay for confirm runs only.
  - **This overrides the practice check's rule.** That rule, set before the run, read "no bomb training, use the 300M net". The reading stays on record as it came out.
- **Why override it:** the rule used the average of the two tables, and all of the improvement was at the self-play table. A breakdown made after the run points the same way. Of the 300M net's bombs that beat a play, 50% came when a normal play would also have beaten it (v0.1: 65%). Each of those cost 0.067 [+0.046, +0.087] points against its best other move. [^bomb-feel]
- **Alternatives:** follow the rule and skip bomb training; train ExIt first and see whether it fixes bombs too; first replay Check A's choices with the 300M net to see which mistakes remain.
- **Reference:** Tesauro & Galperin 1996 (played-out moves to improve a policy; library `tesauro-1996-online-policy-improvement-rollouts.md`). Trudeau & Bowling 2023 (restarting self-play from chosen states, one way to give more bomb practice; `trudeau-2023-go-exploit-search-control.md`). No training method is chosen here, so each arm's plan owes its own search.
- **Limits:** the bomb breakdown was chosen after seeing the results, so it is a reason to try the arm, not proof that it will work. Check A tested v0.1, not the 300M net. Everything here is dev deals against bots.
- **Open, for the next window:** the order of the arms, whether and how they combine, each arm's control, pass rule and budget. The frozen rules of evidence still apply.
- **Revisit if:** an arm's probe shows it does not fit the budget, or the 300M net turns out not to make Check A's mistakes.

[^bomb-feel]: Nate's impression from playing v0.1: it bombs far too early, and on things that do not need a bomb. It also makes little sense to him to bomb about half the time when another play would win the table. This is background; the numbers above are the reason.

## 2026-12-23 — Training arms: where each one starts, and the bomb arm waits (amends "Next step: update the specialist with three training arms")
- **Decision (Nate):**
  - **Order:** first ask the 300M net for its move at Check A's 612 flagged choices. At least a third of the +0.074 left (≥ 0.025 points per hand) → ExIt is built first; less → match-aware first. Neither arm is cancelled.
  - **Start points are split by goal.** ExIt trains 120M more on top of the 300M net (seed 20). Match-aware trains from scratch to 120M. This replaces "every arm starts from the 300M net".
  - **The bomb arm waits.** The bomb check is rerun on the new nets, and Nate decides then. This replaces "all three arms get built".
- **Alternatives:** start every arm from the 300M net (each arm then needs new control runs); build the bomb arm now with more bomb hands, or with older nets or mixed styles as rivals.
- **Rationale:** ExIt corrects a trained net, so it needs one. Match-aware is a different way to train, and three plain 120M nets already exist as free controls. Bomb waste is about 0.002 points per normal hand, and the 300M net already beats the hold rule against 120M nets (−0.027 [−0.043, −0.010]), so training against those probably would not teach holding.
- **Reference:** `results/bomb_timing/practice_dev_n8000-seed49.json`. The split and the one-third bar are this project's choices.
- **Revisit if:** the bomb recheck still shows waste against mixed styles, or the first check cannot price most of the 300M net's moves.

## 2026-12-23 — ExIt arm: play out close late choices on the true deal
- **Decision (Nate):** in each self-play hand, pick one random close choice with ≤ 25 unseen cards, play the other two of the net's top 3 moves to the end on the same deal, and add each move and its score as a training row. Later moves in a play-out are not trained on. One arm and one plain-training control first (seed 24, 120M each); Nate reads the CIs and picks how many more seeds.
- **Alternatives:** re-deal the hidden cards as Check A did (about 42 choices an hour, too slow); play out every turn; pick choices by how the real deal turned out, which would teach luck.
- **Rationale:** the choice is picked only from what the player can see, so one deal's luck averages out over many hands. In the true-hands search, ≤ 25 unseen cards kept +0.090 of the +0.108 points per hand found at every turn.
- **Reference:** Tesauro & Galperin 1996 (library `tesauro-1996-online-policy-improvement-rollouts.md`). Strehl 2026, preprint, on other backgammon engines: "refine it on a selected set of positions whose targets are computed by averaging repeated rollouts of an existing model"; and on restarts: "we linearly ramped it from roughly 10% of its target value up to the target over the first 20 training rounds" (library `strehl-2026-puretd-backgammon.md`). Both games have no hidden cards. One play-out per move on the true deal, and the 750-update ramp, are this project's choices.
- **Limits:** every explore run starts from one net, so a gain is shown for that net only.
- **Revisit if:** a probe shows play-outs slow training too much, or the CI cannot separate the arm from its control.

## 2026-12-23 — Match-aware arm: whole matches, two goals, and a small test for the mix
- **Decision (Nate):**
  - Training plays whole matches (first to 6 alone, cap 10). The net sees all four scores and learns two outputs on every hand: points, and the change in match-win chance over the hand. Moves are picked by a mix of the two.
  - **Mix test first:** four 30M arms from the 300M net (points only, ¼, ½, match only; seed 25), judged by whole matches won on the same deals. Ties go to the mix nearer points. If ½ and match only are the top two, ¾ is run once. If no mix clearly beats points only, stop and ask Nate.
  - **Second reading of the full arm:** the same net with its match goal on, then off. It never replaces the pass rule.
- **Alternatives:** the final match result as every hand's target; the match goal only at tight scores; score as an input with points as the only goal; one net that is told a random mix each match; choosing the mix from saved play-outs (Nate: not an honest test, because no net was trained).
- **Rationale:** the net cannot learn the mix from its own loss, because the mix is a rule for picking moves and not something it predicts. Starting the small arms from one net keeps training luck out of most of the comparison.
- **Reference:** Li et al. 2020 (Suphx, preprint), §3.2: "we use Φ(x^k) − Φ(x^{k−1}) as the reward of the k-th round for RL training", and "using game rewards as a feedback signal cannot differentiate well-played rounds and poorly-played rounds" (library `li-2020-suphx-mahjong.md`). They learned Φ from human games; here it is a table that treats all players as equal. Two outputs and a mix are this project's choices.
- **Revisit if:** the 30M arms cannot be told apart, or the on/off reading and the pass rule disagree.

## 2026-12-23 — Training arms: seeds, pass rules, combining, final runs
- **Decision (Nate):**
  - **Match-aware (and any bomb arm):** the earlier arms' rule. One seed against the three existing 120M nets (seeds 20, 21, 23): 95% CI above 0 against their average, and above all three. Then seed 21 must pass too. No new controls, so the new code with its features off must train exactly like the old code.
  - **ExIt:** promising if the average over the four tables has its CI above 0 and no table is clearly worse than −0.02.
  - **Combining:** both pass → a joint run that must beat its control and keep the match gain. One passes → it goes to the final alone. None → no final runs.
  - **Final runs, pre-registered:** a match-aware winner is retrained to 300M on seeds 0–2; an ExIt winner adds 120M on top, with its own control.
- **Alternatives:** three seeds for every arm from the start (about three times the cost); all changes in one run (a gain could not be traced to one change).
- **Rationale:** one seed screens cheaply and makes no claim; the 3-seed rule applies to the final runs.
- **Reference:** Agarwal et al. 2021 §3: "Statistical concerns cannot be satisfactorily addressed with few runs" (library `agarwal-2021-rl-statistical-precipice.md`). The −0.02 bar is this project's choice.
- **Open, for pre-registration:** whether sealed deals used in the first confirm may be used again.
- **Revisit if:** the features-off check fails, since the existing nets are then no longer valid controls.

## 2026-12-24 — ExIt arm: every close late choice gets the same 11% chance of a play-out (amends "ExIt arm: play out close late choices on the true deal")
- **Decision (Nate):** each close choice with ≤ 25 unseen cards has an 11% chance of being played out, drawn separately for each choice. This replaces one random close choice per hand. "Close" means a top-two gap of at most 0.098 points, from the remaining-mistakes check. Everything else in the amended entry stands.
- **Alternatives:** one pick per hand (the old rule); one pick per hand, with each row weighted by the hand's number of close choices (fair on average, but a few rows would carry most of the weight); play out every close choice (about 300 moves per hand instead of about 72).
- **Rationale:** hands hold different numbers of close choices, from 0 to about 29. One pick per hand gives a choice in a short hand a larger chance than one in a long hand, so the training mix is not the real one. An equal chance per choice keeps the real mix. The percentage sets only the cost, and 11% averages about one played-out choice per hand.
- **Reference:** none — judgment call. The mix argument is arithmetic, and the play-out method is sourced in the amended entry. The 11%, the hand counts and the move counts come from a laptop count of the 300M net's self-play that has no saved script, so they are approximate.
- **Cost:** ExIt takes up to about 1.6–1.7 times as long as plain training. The arm and its same-hours control need about 12–15 h, not 7.3 h.
- **Revisit if:** the teapot probe shows a larger slowdown. Lowering the percentage then cuts the added time and keeps the mix real.

## 2026-12-25 — Self-play may start from a saved net (reopens point 4 of 2026-12-02, "BR gate rules")
- **Decision (Nate):** `train()` accepts `start_checkpoint` without `fixed_policy`: the run is then self-play that carries on from that net. `scripts/train_dmc.py` takes `--start-from` alone only with `--arm`. Points 1 to 3 of the 2026-12-02 entry stand.
- **Alternatives:** Keep the refusal and start the ExIt arm from random weights.
- **Rationale:** The 2026-12-02 entry said warm-started self-play had no use, and named a wanted run as its reason to reopen. The ExIt arm and its control both start from the 300M net. A best response with a forgotten flag is still refused, because it has no arm name.
- **Reference:** None — judgment call. The start point itself is in 2026-12-23, "Training arms: where each one starts".
- **Revisit if:** a best response is trained as self-play by mistake.

## 2026-12-25 — ExIt reading: 2,000 deals, last 3 checkpoints, and a greedy-only fail is unclear
- **Decision (Nate):** The ExIt arm, its control and the 300M net are scored on 2,000 new dev deals (seed 50) at the four tables. A trained net's score is the average over its last 3 checkpoints. A table fails when its whole 95% CI is below −0.02. If greedy is the only table that fails, the result is unclear and a second seed runs. A fail on any other table still counts. Set before any ExIt result was read.
- **Alternatives:** 1,000 deals (error bar ±0.006 on the four-table average). 4,000 deals (±0.003, twice the testing time). The last checkpoint alone (±0.0065 at 2,000 deals, against ±0.004). Counting a greedy-only fail as a fail.
- **Rationale:** The spread comes from the three plain 120M nets (seeds 20, 21, 23) on 1,000 saved deals. At 2,000 deals the test finds a true gain of 0.006 points per hand 80% of the time, about a fifth of the 0.032 left in the step 1 check. On greedy, the same plain nets differ by up to 0.041 [+0.027, +0.055], so training luck alone can fail that table. Limit: those nets each started from scratch, and the arm and its control share a start.
- **Reference:** Own measurement: `scripts/exit_test_size.py`, `results/specialist/checks/exit_test_size.json`. The deals formula is Colas et al. 2018 §4.2, already used by `deals_needed`. The last-3-checkpoint average follows the `specialist_explore` arms.
- **Revisit if:** the arm and its control spread more per deal than these nets did (0.10 on the four-table average).

## 2026-12-25 — ExIt arm stopped after one seed
- **Decision (Nate):** This version of ExIt stops. No second seed runs, and it does not go into the final recipe or a joint run. The match-aware arm is next.
- **Alternatives:** A second seed with its control (about 12 h of training and 70 minutes of scoring). Another version of ExIt now.
- **Rationale:** The rule set before the reading says "not promising": the four-table average is −0.003 [−0.006, +0.001] at equal rows and −0.007 [−0.011, −0.003] at equal hours. No table failed, so the greedy exception does not apply. The arm also kept as many of the flagged mistakes as its control, or more.
- **Reference:** Own measurement: `scripts/exit_reading.py`, `results/specialist/checks/exit_reading.json`. The rule is in "ExIt reading: 2,000 deals, last 3 checkpoints, and a greedy-only fail is unclear".
- **Revisit if:** a version with less luck in each example is worth testing, such as training on the difference between two moves on the same deal.

## 2026-12-25 — Match-aware arm: three outputs and five small arms (amends "Match-aware arm: whole matches, two goals, and a small test for the mix")
- **Decision (Nate):**
  - The net learns three outputs on every hand: points, change in site Elo, and change in match-win chance. Moves are picked by a fixed blend of the three. The loss is the same in every arm.
  - The small test has five arms, 32M rows each, from the 300M net (points / Elo / win): B ½/0/½, C 0/½/½, D ¼/0/¾, E ⅓/⅓/⅓, F 0/1/0. The control is the ExIt control's saved 32M checkpoint, so the arms use its seed, 24.
  - All five arms are judged against the control by the same rule. None is the default. A clear winner can earn one tuning round.
- **Follows from B being an equal arm (Nate agreed):** up to two finalists are trained again on seed 25 beside a new plain seed-25 control, and the higher average on match wins is chosen. The full rules are in the stage plan, step 3a.
- **Alternatives:** The four arms of the amended entry (points only, ¼, ½, match only). A win-or-lose or 1st-to-4th classifier. Loss weights equal to the blend, which would change what each arm learns as well as how it picks. B as the default that the others must beat.
- **Rationale:** The site ranks players by Elo, so Elo is a goal in its own right. The saved play-outs found no blend that clearly gains Elo, but they tested picking and not training. Five arms with two chances each to pass can give a false pass, so a second seed checks the finalists.
- **Reference:** Li et al. 2020 for the before-and-after target (library `li-2020-suphx-mahjong.md`). van Seijen et al. 2017 for one net with an output per reward part (library `big-two-ai/vanseijen-2017-hybrid-reward-architecture.md`). Own measurement: `scripts/match_aware/mix_pricing.py`, `results/specialist_analysis/match_aware/mix_pricing.json`. The blends and the equal loss weights are this project's choices.
- **Limits:** Every small arm starts from one net. The control has no score inputs and one output, so an arm's gain is not from the blend alone; a points-only replay of the best arm separates them.
- **Revisit if:** the probe shows that the test cannot separate the arms in a reasonable time, or the two seeds disagree.

## 2026-12-25 — Match-aware arm: win's loss weight is tested on arm B first (amends "Match-aware arm: three outputs and five small arms")
- **Decision (Nate):** Arm B is trained twice, with win's loss weight at 1 and at 0.7. Points and Elo keep weight 1. The weight with the lower error on the blended guess goes into every other arm, but 0.7 needs a clear lead (95% CI wholly below 0); otherwise the weight is 1. The other B is dropped. The full rule is in the stage plan, step 3a.
- **Alternatives:** Weight 1 with no test (the amended entry). Weight 0.7 with no test. A win weight of about 0.42, which makes the three errors equal in size but then pulls less than the other two. Both weights in all five arms (about 5.5 h more training).
- **Rationale:** Win's targets spread more, so win is about half of the loss at the start. That could crowd points out of the layers the outputs share. At 0.7, the three errors pull about equally hard on those layers at the start. No evidence says which weight trains the better net, and one extra run of about 1.1 h can test it.
- **Reference:** Kurin et al. 2022 (peer-reviewed; library `ml-research/kurin-2022-unitary-scalarization.md`): "no SMTO consistently outperforms unitary scalarization", so the plain sum is the default. Its RL runs normalize rewards, so it does not settle targets of different spread. The 0.7 is this project's own, from a laptop measurement on the 300M net (8 batches, no saved script), so it is approximate.
- **Limits:** One seed per weight, tested on one blend.
- **Revisit if:** an arm's points error is clearly worse than the control's on the same hands.

## 2026-12-25 — Loss weight test: 0.7 also needs an error at least 0.002 lower (amends "Match-aware arm: win's loss weight is tested on arm B first")
- **Decision (Nate):** Weight 0.7 is used only if its blended error is clearly lower (95% CI wholly below 0) and also lower by at least 0.002, about 0.5% of the error. Otherwise the weight is 1. The test uses 2,000 matches. Both numbers are set before arm B is trained.
- **Alternatives:** The interval alone (the amended entry). A second seed of both B runs, about 2.2 h more training. More matches, which does not reduce luck in training.
- **Rationale:** The interval resamples matches, so it covers luck in the matches only. Two runs with the same settings also differ by luck in training. In the ExIt control, checkpoints 35,000 and 37,500 differ by 0.0022 [0.0007, 0.0037] on the same 600 matches, with no setting changed. From the spread between checkpoints, the gap between two such runs, each averaged over three checkpoints, is within about ±0.0015 in 95% of cases. That is a rough estimate and probably too low, because separate runs differ more than checkpoints of one run. With the interval alone, 0.7 would win by luck about 1 time in 4.
- **Reference:** Agarwal et al. 2021 (peer-reviewed; library `big-two-ai/agarwal-2021-rl-statistical-precipice.md`): "Statistical concerns cannot be satisfactorily addressed with few runs." It gives no rule for one run per setting, so the 0.002 is this project's own. It comes from a laptop measurement on the ExIt net and its control (no saved script).
- **Limits:** Still one seed per weight. A real gain smaller than 0.002 is missed, and the weight then stays at 1. Lower error does not promise better play: the ExIt net guesses better than its control, and its arm was not promising.
- **Revisit if:** the test is used for another setting, or a second seed of arm B is trained.

## 2026-12-25 — Match-aware arm: how the two tables count (amends "Match-aware arm: three outputs and five small arms")
- **Decision (Nate):** Each match's results at the nets table and the styles table are averaged with equal weight. An arm is judged on that average. An arm also fails if its match wins are clearly worse than the control's at either table alone (95% CI wholly below 0). Both rules are set before any arm has a score.
- **Alternatives:** The average alone. A separate pass at each table. More weight on the nets table.
- **Rationale:** Equal weight follows the ExIt reading, and no evidence supports another weight. An average alone can hide a loss to strong nets behind a gain against weak bots. A separate pass at each table would ask each one to show a gain alone, with a wider interval.
- **Reference:** Schultzberg et al. 2024 (preprint; library `big-two-ai/schultzberg-2024-risk-aware-ab-decisions.md`) ships a change only if "at least one success metric is significantly superior" and "none of the success, guardrail or deterioration metrics are significantly inferior". Balduzzi et al. 2018 (peer-reviewed; library `big-two-ai/balduzzi-2018-re-evaluating-evaluation.md`): "It is easy, and all too common, to bias task-suites in favor of particular agents or algorithms." The equal weights and the check on wins at each table are this project's choices.
- **Limits:** Standard practice corrects the interval when any one of several measures can pass an arm (Schultzberg et al.). This rule does not. With five arms and two measures, luck in the matches alone can pass at least one arm that is no better, up to about 25% of the time. The seed-25 recheck is the guard, so "promising" is not a claim.
- **Revisit if:** a third table is added, or an arm fails on one table alone while its average is clearly up.

## 2026-12-26 — Match-aware arm: B, E and F are trained to 60M (amends "Match-aware arm: three outputs and five small arms")
- **Decision (Nate):** No arm is promising at 32M rows, but match-aware does not stop yet. Arms B, E and F train again from the 300M net, to 60M rows. C and D stop. Three rules, set before the runs, decide what follows: a promising arm earns a second seed; a tie with a clearly smaller gap than at 32M earns one run to 120M; anything else closes match-aware. The full rules are in the stage plan, step 3a.
- **Alternatives:** Stop match-aware now. Train only E, the best arm, to 120M. Train all five arms on.
- **Rationale:** 32M rows may be too short. B, E and F each win clearly more matches at 32M than at 24M and 28M (+0.9 ± 0.7, +0.9 ± 0.7 and +1.1 ± 0.7 pp), and their losses still fall. C, D and the control show no clear rise. Three arms to 60M do not bet on E, whose lead over the others may be luck.
- **Reference:** None — judgment call on training length. Own measurement: the match rows in `results/specialist/runs/`, compared by checkpoint (no saved script yet).
- **Limits:** The choice to go on was made after the results were read, and the rise rests mostly on one checkpoint per arm. So the next test uses new deals and rules set now. Three arms give three chances to pass by luck, so a pass earns a second seed and is not a claim.
- **Revisit if:** the 60M results are read.

## 2026-12-27 — Match-aware arm closed (follows "Match-aware arm: B, E and F are trained to 60M")
- **Decision (Nate):** Match-aware closes, by the third rule set before the 60M runs. No more blends, no separate match part, no seed-25 recheck and no full arm from scratch.
- **Alternatives:** Train B on to 120M, since its gap shrank the most (+0.42 pp [−0.05, +0.88]). Run the full arm from scratch anyway. Build a separate match part for the net.
- **Rationale:** At 60M rows, B, E and F still win clearly fewer matches than the control (−0.9, −1.0 and −1.6 pp) and score less Elo. No gap clearly shrank since 32M. Keeping the rule matters most when an arm is close to it, because the reason to go on was already found after seeing results once.
- **Reference:** None — judgment call, made in advance (2026-12-26). Own measurement: `results/specialist/checks/match_arm_reading_60m.json`.
- **Limits:** One training seed per arm. Every arm started from a net trained on points for 300M rows, so this does not show that match training from scratch fails.
- **Revisit if:** a from-scratch run is planned for another reason, or a cheap way to change play only at tight scores appears.

## 2026-12-28 — The specialist stage closes (Phase A); next is the generalist decision point
- **Decision (Nate):** Phase A, improving the specialist, closes. That covers `specialist_levers`, `specialist_arms` and the exploit net question. The generalist stage starts next, with the choice of its approach. That choice is not made here.
- **Alternatives:** Find out what the exploit net's hole is. Train the exploit net further. Run the bomb recheck (`specialist_arms`, step 4) first.
- **Rationale:**
  - Neither trained arm beat its control: ExIt (2026-12-25) and match-aware (2026-12-27).
  - The exploit net's hole is small, about 1 point per 130 hands, and 180M samples of ordinary self-play gain more against the same net.
  - Claude put the chance that studying the hole clearly improves the specialist at about 5%. That is a guess, not a measurement.
- **What this leaves:** The confirmed specialist is still the 2026-12-06 one. The bomb recheck was not run, so no bomb arm was built or ruled out by a test.
- **Reference:** None — judgment call (order). Decision log 2026-12-07, "Long-term order". Own measurement: `results/specialist/checks/exploit_cause.json`.
- **Revisit if:** the generalist work needs a stronger specialist to start from or to learn from.

## 2026-12-28 — Generalist approach: RL only, from the 300M net; aims now rank equally (amends "Long-term order")
- **Decision (Nate):** The generalist is one self-play network for all six configs, an MLP first and then a transformer. There is no LLM track. Training starts from the 300M dev net (W1024, seed 20, `checkpoint_093750`). ML-job skills and the best bot now count the same.
- **Alternatives:** An LLM fine-tuned as the generalist. An LLM fine-tuned on 4p1d and compared with the specialist. RL first, with an LLM test behind a gate (Claude's recommendation). Starting from the 480M ExIt control, which scores +0.0112 [+0.0060, +0.0164] higher on dev deals.
- **Rationale:** Self-play needs no teacher, and five of the six configs have none. A fine-tuned LLM copies its teacher, so it is unlikely to pass the specialist. The cost is that Nate gets no LLM fine-tuning practice from this project. The 300M net has matching nets for seeds 0 to 2, so the confirm can repeat the same recipe. The 480M net does not.
- **Reference:** Wang et al. 2025 (preprint, listed as accepted at NeurIPS 2025; library `big-two-ai/wang-2025-llm-complex-card-games.md`): "with the increasing amount of training data, the performance of the LLM in Doudizhu and Guandan gradually approaches that of the teacher model". Searched for a self-play net warm-started from one player count and trained on several: nothing found.
- **Revisit if:** the pilot fails its rule, or Nate wants the LLM practice.

## 2026-12-28 — Generalist first stage: score, build, 60M pilot; reading rule set before any run
- **Decision (Nate):** The first stage scores the existing players on all six configs, makes training deal all six, and trains one 60M pilot from the 300M net. The transformer is the next stage. The pilot is read on the average paired gap to the untrained-on-mix 300M net over the five new configs, 1,000 dev deals each. 95% CI above 0: go on. CI contains 0: Nate decides on one extension. CI below 0: stop and check the loop. The 4p1d loss is reported with no fail line.
- **Alternatives:** Build the transformer in the same stage. Stop after the scoring. A 30M pilot. A 4p1d fail line at −0.05 or −0.02.
- **Rationale:** The transformer reuses this loop and has the pilot's scores to beat, so a failure can be traced to the loop or the network. Some 4p1d loss is expected when practice is split six ways, so a fail line would be arbitrary. Where the heuristic does not clearly beat greedy, greedy is that config's yardstick.
- **Reference:** None — judgment call (scope and pass rule).
- **Limits:** One training seed on dev deals, so this is a go or no-go and not a claim. The average can hide one bad config, so any config clearly below 0 is flagged.
- **Revisit if:** the scoring shows the 300M net already plays the five new configs well, or the probe puts the pilot far over 6 hours.

## 2026-12-29 — Generalist long runs: both starts, no tuning arms, before the transformer arms
- **Decision (Nate):** Two MLP runs on all six configs, up to 600M new samples each: one from scratch, one from the 300M dev net. They keep the specialist's settings (W1024, Adam 3e-4, window 15, ε 0.01, MSE) with no tuning arms first. They are compared at equal new samples. If teapot can only run one at a time, the scratch run goes first. The runs move ahead of the transformer steps in the stage plan.
- **Alternatives:** Tuning arms on the mix first (net size, learning rate, history). Only the run from the 300M net. Only the scratch run. Freezing the specialist and training a small added part.
- **Rationale:** The pilot learned all six configs with these settings. On 4p1d, changes to depth, history, random moves and the output head gave no overall win. The scratch run is the fair baseline for a transformer that also starts from scratch, and the other run is the likelier best bot. A frozen specialist mainly protects 4p1d play, where the pilot showed no clear loss against the heuristic.
- **Reference:** Own measurements: decision log 2026-11-29 Finding (sets 5–9), 2026-12-06 Finding (width), `results/generalist_explore/pilot_reading.json`. Literature: none for a self-play net warm-started from one player count (searched, 2026-12-28 entry).
- **Limits:** One training seed each on dev deals, so this picks a direction and is not a claim. Nets wider than 1024 and other learning rates were not tested on the mix.
- **Revisit if:** the two-deck configs flatten early, which would point at net size or history.

## 2026-12-29 — Generalist long runs use GPU players (reopens "the arms run on today's actor", notebook 2026-11-25)
- **Decision (Nate):** Both long runs play their training hands with the fast actor: 32 processes, 16 hands each, each process with its own copy of the net on the GPU. The fast actor gets two additions. It deals all six configs, and it can start from a saved net.
- **Alternatives:** Keep the CPU players, at about 18 to 20 hours per run. Fewer hands per process (32 × 8). More hands per process (24 × 32).
- **Rationale:** In November the fast actor was slower than the CPU players (×0.63 to ×0.86), so it stayed off by the ×1.5 rule. That test used 4p1d and more hands per process. On the long run's own settings it is now about ×2.7 from scratch and ×3.0 from the 300M net, which passes the rule. 32 × 16 was the fastest of the three settings.
- **Reference:** "Actor throughput: build with a net in each actor" (2026-11-25), which cites DouZero for this placement. Own measurement: a short teapot probe on a throwaway patched copy, 2026-12-29. The probe of the finished code replaces it before launch.
- **Limits:** Only speed and a normal loss were measured. The playing strength of a net trained this way was not. Its hands are finished by weights about 2 updates old. GPU memory reached 21.8 of 24 GB, so another job on the same GPU could stop a run.
- **Revisit if:** the finished code is under ×1.5, a config gets under 10% of the samples, or the loss leaves the CPU players' range.

## 2026-12-30 — M6 transformer block: pre-LN first, GTrXL gate on three triggers (closes the block form left open in "M6 transformer size probe", 2026-12-07)
- **Decision (Nate):** Blocks are pre-LN. The gate is built and raced only if a pre-LN arm diverges, the best pre-LN arm trails the MLP at equal samples, or 8 layers score worse than 4. The triggers are read from round 2 of the search, never round 1.
- **Alternatives:** Gate from the start. Build both and race them now. Add the gate only on divergence, which misses a net that learns slowly.
- **Rationale:** The two closest papers disagree on whether the gate helps. It about doubles the weights per layer. Our fixed end-of-hand targets, warmup and clipping should lower the risk of divergence (inference, not tested).
- **Reference:** Parisotto 2020, arXiv 1910.06764, Table 1: pre-LN 107.0, GRU gate 117.6. Table 3, "Percentage of the 25 parameter settings where the training loss diverged": pre-LN 16%, GRU gate 0%. Against: Esslinger 2022 (DTQN), arXiv 2206.01078, §5.3: "the version with both identity map reordering and GRU-like gating performs worst on hallway." The same paper found pre-LN alone "significantly worse than the other versions". Library: `parisotto-2020-gtrxl-stabilizing-transformers.md`, `esslinger-2022-deep-transformer-q-networks.md`.
- **Revisit if:** a trigger fires.

## 2026-12-30 — M6 speed floor: 1/3 of the W1024 MLP on the whole training loop (replaces the measure in "M6 throughput floor", 2026-12-07)
- **Decision (Nate):** The transformer must reach 1/3 of the W1024 MLP's samples/s on the whole training loop. Both run the six-config mix, back to back, on the same box with the same players, for at least 10 minutes each. The 2026-12-07 fallbacks stand.
- **Alternatives:** Player rate per config (the old measure). No floor.
- **Rationale:** GPU players share the GPU with the learner, so player rate alone no longer predicts run time. The MLP long runs reach about 21,400/s, which puts the floor near 7,100/s.
- **Reference:** None — judgment call (budget).
- **Revisit if:** the player design changes, or hours stop being plentiful.

## 2026-12-30 — M6 transformer tokens are built inside the net; the last-move block is dropped (details for "M6 transformer tokens", 2026-12-07)
- **Decision (Nate):** The net builds its tokens from the existing inputs, and `encode.py` does not change. My played cards = deck − hand − unseen − opponents' played. Unseen cards get no owner vector.
- **Alternatives:** A new encoding in `encode.py`. A "no owner" vector. One extra token per opponent's last move.
- **Rationale:** Both nets read the same inputs, so the comparison stays fair. The "unseen" vector already says there is no owner. Of 177,544 last moves checked, 100 (0.06%) were older than the 15-move window and came from a player still in the hand.
- **Reference:** Own measurement: a throwaway laptop check, script not committed. `test_sort_cards_matches_the_real_game` covers my played cards. Outside sources: see the 2026-12-07 entry.
- **Revisit if:** the window drops below 15.

## 2026-12-30 — M6 transformer starting sizes and weight decay
- **Decision (Nate):** 4 heads of 32 numbers, feed-forward 512, no dropout, summary 128, Q head 512 wide, AdamW weight decay 0.01. All are starting points for the search.
- **Alternatives:** 2 heads of 64 or 8 of 16. Smaller feed-forward. Dropout 0.1. Q head 1024, like the MLP.
- **Rationale:** Published nets use 16 to 64 numbers per head, and 32 is in the middle. Four times the width is a common feed-forward size. Dropout helps translation but is rare in RL.
- **Reference:** Turc 2019, arXiv 1908.08962, §5: "We always fix the number of self-attention heads to H/64 and the feed-forward/filter size to 4H." Monroe 2024, arXiv 2409.12272, §III: "an embedding depth of 1024, a head count of 32, and a feedforward depth of 4096" (32 per head). DTQN, Table 2: 8 heads, width 128 (16 per head). Vaswani 2017, arXiv 1706.03762, §6.2: "quality also drops off with too many heads." Hausknecht 2022, arXiv 2202.11818, §1: "dropout is rarely applied." Weight decay: PyTorch's AdamW default. Library: `turc-2019-compact-bert-models.md`, `monroe-2024-chessformer.md`, `esslinger-2022-deep-transformer-q-networks.md`, `vaswani-2017-attention-is-all-you-need.md`, `hausknecht-2022-consistent-dropout.md`.
- **Revisit if:** the search favors another value.

## 2026-12-30 — M6 transformer search: many short runs first (replaces "lr sweep at (d128, L4), then the size grid", 2026-12-07)
- **Decision (Nate):** Round 1 runs about 16 random setting mixes for 20M samples each. Round 2 continues about 5 to 100M and keeps at least one slow starter. Round 3 repeats the best 2 on 3 new training seeds. Run counts are fixed after the speed test.
- **Alternatives:** Learning rate first, then size (the old plan). A few longer arms.
- **Rationale:** Learning rate and size can interact, and the old order misses that. Early leads can fade: W1024 led W512 by 0.025 at 120M and by nothing at 300M. The cost is that we learn which mix wins, not exactly why.
- **Reference:** Li 2020 (ASHA), arXiv 1810.05934, §3.1: "allocate a small budget to each configuration, evaluate all configurations and keep the top 1/η". §4.1, benchmark 2: "all methods comfortably beat random search". It does not test self-play RL. Andrychowicz 2021, §3.7: "the learning rate influences the performance very strongly". Eimer 2023, abstract: "separation of tuning and testing seeds". Fading lead: decision log 2026-12-06 Finding (M4 confirm). Library: `li-2020-asha-hyperparameter-tuning.md`, `andrychowicz-2021-what-matters-on-policy-rl.md`, `eimer-2023-hyperparameters-in-rl.md`.
- **Limits:** This is more tuning than the MLP had, so any "transformer wins" claim states both budgets.
- **Revisit if:** round 1 and round 2 rankings disagree strongly.

## 2026-12-30 — M6 transformer starting weights
- **Decision (Nate):** Weights in the transformer part start at N(0, 0.02²) and biases at 0. LayerNorm and the Q head keep PyTorch's defaults.
- **Alternatives:** PyTorch's defaults everywhere. GPT-2's extra 1/√(2L) scaling on each block's outputs.
- **Rationale:** With PyTorch's defaults, 4 untrained layers add only 0.27 times the size of the starting tokens. With 0.02 they add 3.1 times.
- **Reference:** Radford 2018 (GPT-1, technical report), §4.1: "Since layernorm [2] is used extensively throughout the model, a simple weight initialization of N (0, 0.02) was sufficient." Searched for a source at width 128 or in RL: nothing found. Own measurement: 585 real 4p1d decisions, 5 seeds, laptop script not committed; 8p2d gave the same picture. Library: `radford-2018-gpt1-generative-pre-training.md`.
- **Limits:** The measurement shows a healthier start, not better learning.
- **Revisit if:** the starting-loss gate fails, or 8 layers train unstably.

## 2026-12-30 — M6 transformer blocks use GELU
- **Decision (Nate):** The feed-forward part of each block uses GELU. The Q head keeps ReLU.
- **Alternatives:** ReLU everywhere.
- **Rationale:** GELU is a common choice in transformers. ReLU keeps the Q head the same as the MLP net's layers.
- **Reference:** Radford 2018, §4.1: "For the activation function, we used the Gaussian Error Linear Unit (GELU)". Hendrycks 2016, arXiv 1606.08415, defines it. Library: `radford-2018-gpt1-generative-pre-training.md`, `hendrycks-2016-gelu.md`.
- **Revisit if:** a search result points at the activation.

## 2026-12-30 — M6 transformer learner uses gradient accumulation
- **Decision (Nate):** The learner sends its 3,200-sample batch through the transformer in parts of 400. It adds up the gradients, then clips and steps once. The MLP still takes the whole batch at once.
- **Alternatives:** bf16 autocast, which about halves memory and changes the numerics. Activation checkpointing, which is slower. Players on the second GPU, which halves how many arms run at once.
- **Rationale:** One update of the 4-layer net grew laptop memory by 14.3 GB, and by 1.9 GB in parts of 400. The card has 24 GB, and the MLP run with 24 players already used 19.8. The net has no batch norm or dropout, so the gradient is the same up to float rounding (relative gap 4e-5).
- **Reference:** Huang 2019 (GPipe), arXiv 1811.06965, §2.2: "gradients from all M micro-batches are accumulated and applied to update the model parameters". Weighting a smaller last part by its share of the batch is our own arithmetic. Own measurement: one real six-config batch, laptop CPU, script not committed. Library: `ml-research/huang-2019-gpipe.md`.
- **Limits:** GPU memory with the transformer's players is not measured yet. The speed test records it.
- **Revisit if:** the speed test shows that 400 is slow or still does not fit, or a layer that mixes samples (batch norm) is added.

## 2026-12-30 — M6 transformer weight decay skips biases, norm gains and single vectors
- **Decision (Nate):** AdamW's weight decay applies only to weights with two axes: the matrices and the embedding tables. It skips biases, LayerNorm gains, the CLS vector and the on-table vector. This changes the stage plan's "applies to every weight". The value in the entry "2026-12-30 — M6 transformer starting sizes and weight decay" stays 0.01.
- **Alternatives:** Decay on every weight, which is what PyTorch does if nothing is named.
- **Rationale:** The search tries decay 0.1 at learning rate 1e-3. Over 31,250 updates, that decay alone multiplies a weight by about 0.04. A LayerNorm gain that small nearly shuts off its layer. The arm would then test shrunken norms, not weight decay.
- **Reference:** Radford 2018 (GPT-1, technical report), §4.1: "We also employed a modified version of L2 regularization proposed in [37], with w = 0.01 on all non bias or gain weights." Library: `radford-2018-gpt1-generative-pre-training.md`. Skipping the two single vectors is our own extension: each has one axis, like a bias.
- **Limits:** No run compares the two rules.
- **Revisit if:** the norms of the CLS or on-table vector grow without limit in a long run.

## 2026-12-31 — Generalist long runs: 24 GPU players, and a run goes on with up to 3 lost (amends "Generalist long runs use GPU players")
- **Decision (Nate):** Each long run uses 24 player processes instead of 32, with 16 hands each. A run goes on with up to 3 of its 24 players lost. It stops at a fourth, or if the learner fails. Nate set the player count and the lost-player rule on 2026-12-30.
- **Alternatives:** Stop a run at its first lost player. Add a cap on each player's GPU memory first, then start the runs again.
- **Rationale:** With 32 players, GPU memory reached the 24 GB limit and players died in both runs. The learner takes hands from the players that are left, so the samples stay valid. One lost player costs at most about 4% of the speed.
- **Reference:** None — judgment call. Own measurements: stage plan `generalist_explore`, section 2.
- **Limits:** 24 players did not remove the cause. Memory still grew, and the run from the 300M net lost one player.
- **Revisit if:** another long run uses GPU players. Cap the memory first.

## 2026-12-31 — Generalist long runs are read against five kinds of opponent, none gating (replaces the 2026-12-29 reading rule)
- **Decision (Nate):** Both 600M nets are scored against random, greedy, heuristic, a styles table and a learned-nets table, as the specialist was. Each is played at 150M, 300M, 450M and 600M. None of them is gating. Nate weighs the results together. The 60M pilot generalist replaces the 60M specialist in the styles table, and both tables run on all six configs.
- **Alternatives:** The heuristic alone before 600M, or all five at 450M and 600M only. Heuristic only, with the better start named by one average gap. The two 600M nets head-to-head. The specialist's own tables, on 4p1d only.
- **Rationale:** Nets that tie against the heuristic can differ against mixed tables, as the oracle arm did (Finding of 2026-12-11). The specialist's nets never trained on the other five configs, so they are weak opponents there. The specialist's 300M run was also scored against several kinds of opponent along its whole curve.
- **Reference:** None — judgment call. Own measurements: `results/generalist_explore/pilot_reading.json`.
- **Limits:** The rule changed after training and before any scoring. One training seed each, on dev deals.
- **Revisit if:** a claim is needed. That is the pre-registered `generalist` confirm.

## 2026-12-31 — M6 speed floor compares each net at its own fastest player layout (changes "the same players" in "M6 speed floor", 2026-12-30)
- **Decision (Nate):** In the speed test, each net runs with the player layout that is fastest for it. The MLP keeps 24 players of 16 hands. The transformer uses 12 players of 32 hands, in the arms too. The floor stays at 1/3. A result of 0.31 or more is enough to start round 1.
- **Alternatives:** The same layout for both nets, as logged before. A stop below 1/3.
- **Rationale:** Each net would train with its fastest layout, so this ratio is the real cost of choosing the transformer. It is also the strict choice: with 12 × 32 the MLP is slower, and the ratio would look better. Both layouts keep 384 hands in play.
- **Reference:** None — judgment call (budget). Numbers: lab notebook 2026-12-31, "Transformer speed".
- **Revisit if:** the speed test gives less than 0.31.

## 2026-12-31 — M6 transformer blocks train in 16-bit numbers
- **Decision (Nate):** The learner computes the matrix products of the transformer's blocks in 16-bit numbers (bf16), in all arms. Weights, optimizer, the running sum of tokens, LayerNorms and the Q head stay in 32 bits. The players, the saved weights and scoring are 32-bit too.
- **Alternatives:** 32 bits everywhere, as before. bf16 in the whole net, which was no faster and would round the scores. TF32 products, which gave 6%.
- **Rationale:** Training is about 30% faster. The gradient of a batch moves by 0.4% on a new net and 1.1% on a net after 400 updates; taking half the batch moves it by 4% and 12%. After 1,000 updates the training loss was 0.58 of the score variance, against 0.60 in 32 bits. All arms use it, so they still compare with each other.
- **Reference:** Kalamkar 2019, arXiv 1905.12322 (preprint), abstract: the same results as 32-bit "in the same number of iterations and with no changes to hyper-parameters". Library: `ml-research/kalamkar-2019-bfloat16-training.md`. Numbers: lab notebook 2026-12-31, "Transformer speed, second round".
- **Limits:** That study has no transformer. Our check is one seed, 3.2M samples and training loss only, so a small effect on final play would not show.
- **Revisit if:** an arm diverges, or the best arm plays worse than expected. Then it is trained again in 32 bits.

## 2027-01-01 — M6 transformer round 2: seven arms to 100M samples, whole-hand history back in for one of them
- **Decision (Nate):** Round 2 trains seven arms on from 20M to 100M samples: the five that round 1's rule kept, width 256 at 3e-4, and whole-hand history at 3e-4. It runs before the MLP long runs' scoring, which pauses. Whole hand is dropped for good if it is not ahead of its 15-move twin at the end.
- **Alternatives:** The five kept arms only. Leave whole hand out, as round 1's rule said.
- **Rationale:** Width 256 at 3e-4 missed the cut by 0.001. Nate expects history to matter more once the net is stronger: opponents' moves say more when they are good. At 3e-4 whole hand was 0.035 behind its twin at 8M samples and 0.005 behind at 20M.
- **Reference:** None — judgment call. Own measurements: `results/generalist_explore/transformer_round1.json`. Against it: at 1e-4 the gap grew from 0.003 to 0.020, and the specialist MLP gained nothing from a 96-move window.
- **Limits:** Adding both arms came after seeing round 1's results. One training seed per arm. Scored against heuristics, which may hide what history is worth.
- **Revisit if:** mixed tables with learned nets show whole hand ahead where heuristics do not.
