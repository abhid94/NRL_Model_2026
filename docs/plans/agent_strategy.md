# NRL 2026 Project — Agent Strategy

> How to leverage subagents (via the Claude Code `Agent` tool) to systematically improve picks, mine insights the raw data doesn't surface, and operationalise the weekly workflow.

**Last updated:** end of Round 10, 2026 season.

---

## 1. Why use agents here

The main session has two binding constraints: **context window** (large reads of CSVs, parquets, and DB dumps fill it fast) and **single-thread execution** (sequential reads + writes are slow when you need 8 things at once before Friday kickoff). Subagents fix both:

- **Specialisation** — an `AI Engineer` agent thinks about per-position calibration differently than I do globally; a `Trend Researcher` does websearch differently than I do.
- **Parallelism** — dispatching 4 research agents on Thursday for late-mail / weather / sharp-money / coach-pressers in parallel = 1 round of latency instead of 4.
- **Context isolation** — agents return short reports; the main session never sees the raw fetches that fill 30K tokens of noise.
- **Reproducibility** — agent prompts are checked-in templates the user can re-run weekly without re-thinking the brief.

The agents are NOT here to replace human judgement on stakes or to bypass the leakage rules in CLAUDE.md. They are research / analysis / operational helpers.

---

## 2. Agent layers (what each is good for)

### Layer 1 — Research agents (find what the data doesn't show)

The model uses prior stats, odds, lineups, and venue. It does **not** see:
- Late team-news / injury withdrawals after the official 4pm Tuesday team lists
- Weather forecasts at kickoff time (wet weather → forwards over backs)
- Coach press conferences signalling debutant minutes or rested stars
- Sharp money movement (bookies adjusting lines on big bets — a leading indicator)
- Twitter / Reddit warm-up reports (player tweaked something at captain's run)
- Bookmaker account-limit notices (which of your accounts are throttled)

**Recommended agent type for each:** `Trend Researcher` (market intelligence) or `general-purpose` with WebSearch + WebFetch.

### Layer 2 — Data-mining agents (find what's in the DB but unmined)

The 392-column feature store + `player_stats_2026` + `score_flow_2026` hold patterns we have not modelled explicitly:
- Player-pair correlations (e.g., "when Walker plays alongside Mitchell, Walker's try rate is 28% — without Mitchell it's 38%")
- Heatmap-of-tries by field zone per team (where on the field they score — score_flow has `period_seconds` but not field zone — need to mine from `try_assists`/`line_breaks` patterns)
- 1v1 specific matchup history (e.g., Burns vs Addo-Carr in past meetings)
- Venue-player affinity (some players score more at specific venues)
- "Hot streak vs reversion" classifier (2-game brace scorers → next-game try rate empirically)

**Recommended agent type:** `Data Engineer` for ETL + `AI Engineer` for the modelling layer. `general-purpose` works for one-off mining.

### Layer 3 — Workflow / ops agents (do the repetitive weekly work)

Each round generates the same workflow:
1. Monday: settle the prior round's bet card against actuals, compute CLV
2. Monday: update memory (`MEMORY.md` + topic files) with lessons learned
3. Tuesday: rebuild feature store, retrain model
4. Wednesday: validate predictions, sanity-check picks
5. Thursday: run Layer 1 research agents in parallel
6. Thursday late: generate the round analysis MD
7. Friday: final-mail check, place bets

**Recommended agent type:** `general-purpose` for the operational layer, `Senior Project Manager` if you want explicit task decomposition.

### Layer 4 — Model improvement agents

When you want to ship a real model change (not just a rule tweak), the work is heavy enough to benefit from a specialist.

**Recommended agent types:**
- `AI Engineer` — per-position calibration refit, ensemble experiments, Optuna search
- `Data Engineer` — new feature pipeline (e.g., line-movement features, sentiment features)
- `architect-review` — system design review if introducing a new data source or service
- `code-reviewer` / `superpowers:code-reviewer` — review the diff before commit

### Layer 5 — Risk / strategy agents

Long-horizon decisions (when to stop betting, when to reduce stake, which bookmakers to rotate to).

**Recommended agent types:**
- `Analytics Reporter` — weekly P&L + drawdown report
- `Finance Tracker` — bankroll growth model, ROI dashboards
- `general-purpose` — ad-hoc strategic Q&A ("should we add a Monday market sweep?")

---

## 3. Concrete agent prompts (copy-paste these)

> Every prompt below is **self-contained** — agents don't see the main session, so they need the full brief.

### 3a. Pre-round late-mail scraper (Layer 1, run Thursday before R11)

```
subagent_type: Trend Researcher (or general-purpose)
description: NRL R11 late-mail + injury scan

prompt: "I need a focused scan of late team news for NRL 2026 Round 11 (games starting Thu/Fri/Sat/Sun this week). The 8 R11 fixtures and venues are listed in matches_2026 round=10 — query the DB at /Users/abhidutta/Documents/repos/NRL_2026_Model/data/nrl_data.db for the schedule first.

For each of the 8 games, websearch:
1. Any injury updates / late withdrawals in the last 48 hours
2. Confirmed playing status of: <list any high-edge model picks here, e.g., Clifford, Iro, Walker, Willison, DCE, Luai>
3. Weather forecast at kickoff time for the venue (wet/dry — wet weather shifts try value toward forwards)
4. Coach press conference notes (any 'rest a star', 'give X a debut' signals)
5. Sharp money / line movement reports — has any pick been steamed in or drifted?

Use only reputable sources: nrl.com, foxsports.com.au, bigleaguedata.com.au, the official team Twitter accounts, BoM weather, Sportsbet/TAB blogs. **Cite every URL you used.**

Report (under 600 words) structured as 8 game sections, each with a single 'IMPACT ON OUR PICKS' line indicating whether any of our planned R11 picks are at risk.

You may NOT modify any files. Read-only research."
```

### 3b. Post-round auto-settle agent (Layer 3, run Monday)

```
subagent_type: general-purpose
description: Settle R{N} bet card vs actuals

prompt: "Round {N} of the NRL 2026 season has completed. The bet card was published at data/backtest_results/round_{N}_analysis.md.

Tasks:
1. Read the round_{N}_analysis.md bet card section (§7).
2. Query player_stats_2026 (round_number={N}) in data/nrl_data.db for try outcomes of every player named in the bet card (singles, combos, 4F dart, all 3 slates).
3. Compute: hit/miss per single, hit/miss per combo (combo wins only if all legs hit), 4F dart hit/miss, and per-slate hit count out of 8.
4. Compute returns, ROI, and update the rolling R7-R{N} table.
5. Write a 'Settled Bet Card' section to data/backtest_results/round_{N}_settled.md (200 lines max).
6. Append 1-3 lessons learned to /Users/abhidutta/.claude/projects/-Users-abhidutta-Documents-repos-NRL-2026-Model/memory/ as a new topic file plus pointer in MEMORY.md.

Do NOT modify any source code. Do NOT commit anything to git. Use Python+pandas+sqlite for the data work.

Report (under 300 words) with: P&L, ROI, top-3 winning picks, top-3 misses, and any pattern you spotted (e.g., 'all our SR picks missed in blowout games')."
```

### 3c. Player-pair correlation miner (Layer 2, run once now)

```
subagent_type: Data Engineer (or AI Engineer)
description: Mine R1-R10 player-pair try correlations

prompt: "Mine R1-R10 NRL 2026 data for player-pair try correlations. The hypothesis: same-team player pairs (especially spine+SR or CE+WG on the same edge) show positive correlation. If team scores 6+ tries, both players are likely to score; if team scores 0-2, neither does. We want quantitative numbers to use in SGM construction.

For each team's top-10-most-played players in R1-R10:
1. Build a (player_a, player_b) within-team matrix from player_stats_2026.
2. Compute P(B scored | A scored) and P(B scored | A did NOT score) for each pair.
3. Compute lift = P(B|A) / P(B|not A) for each pair.
4. Flag the top 30 pairs with lift > 1.5 (strongly correlated) and highlight which player-pairs are SGM-worthy.

Bonus: compute P(both score) and compare to bookmaker SGM odds (use bookmaker_odds_2026 to construct synthetic SGM probabilities if SGM-specific odds aren't there).

Output: a markdown report at data/backtest_results/player_pair_correlations.md (250 lines max) with the top-30 pair table and 3-5 actionable SGM recommendations.

Do not modify code. Read-only mining."
```

### 3d. Per-position calibration auditor (Layer 4)

```
subagent_type: AI Engineer
description: Audit model calibration by position group

prompt: "The model (CalibratedGBM v5B) uses a global isotonic calibrator. Hypothesis: it's miscalibrated per position group — FE and SR likely over-confident, WG correctly calibrated.

Tasks:
1. Load predictions_2026_R{1..10}_*.csv from data/backtest_results/prediction_logs/.
2. Join to player_stats_2026 actuals (round=N).
3. For each position group (WG/FB/CE/FE/HB/SR/LK), build a reliability diagram (predicted prob bin vs actual hit-rate).
4. Compute Brier score and calibration error per group.
5. If FE or SR shows >0.05 calibration error: design a per-position isotonic refit (sklearn IsotonicRegression per group) and estimate the expected ROI lift on R7-R10 bets if the refit had been in place.

Do NOT implement the refit in src/. Just plan it. Output a markdown plan at data/backtest_results/calibration_audit_R1_R10.md with the reliability diagrams (markdown tables), the per-group Brier scores, and the implementation sketch.

Constraint: respect CLAUDE.md leakage rules. Walk-forward only for any back-test."
```

### 3e. Drawdown sentinel (Layer 5, run weekly)

```
subagent_type: Analytics Reporter (or Finance Tracker)
description: Weekly P&L + drawdown report

prompt: "Compute the running bankroll and drawdown status as of end of R{N}, NRL 2026 season.

Tasks:
1. Read data/backtest_results/round_{1..N}_settled.md to sum stakes + returns per round.
2. Track running bankroll starting at $10,000.
3. Compute max drawdown (peak-to-trough %).
4. Apply the warning/halt/stop thresholds from CLAUDE.md §11: 15% warning → reduce to 15% Kelly; 25% halt → pause 2 rounds; 40% stop → full audit.
5. Recommend stake adjustment for R{N+1}.

Output a 1-page markdown at data/backtest_results/drawdown_report_R{N}.md with: current bankroll, peak bankroll, current drawdown %, recommendation, and a simple equity curve (markdown table is fine).

Read-only. No code changes."
```

### 3f. Weekly matchup brief generator (Layer 2, run Thursday for R{N})

```
subagent_type: Data Engineer
description: Generate matchup brief HTML for R{N}

prompt: "Run scripts/generate_matchup_brief.py --round {N} from /Users/abhidutta/Documents/repos/NRL_2026_Model. The script reads data/feature_store/matchup_pack_2026_r1_r10.parquet (rebuild it first with scripts/build_matchup_pack_2026.py --as-of-round {N+1} if R{N-1} actuals just landed) and the latest predictions CSV in data/backtest_results/prediction_logs/predictions_2026_R{N}_*.csv. Writes data/backtest_results/matchup_brief_R{N}.html.

Constraints: strictly 2026 R1-{N-1} data — no 2024/2025. Read-only — do not modify src/ code. Do not commit. The amplifier acts as INFORMATION not as an auto-filter (per the R6-R10 retro at data/backtest_results/matchup_brief_retro_R6_R10.md). Surfaced picks come from the predictions' raw edge ranking; the brief annotates each pick with amplifier/jersey_matchup_score/blowout_flag so the human user decides whether to confirm or demote each pick.

After the script runs, report a 200-word summary of the 8 games' environment forecasts (expected tries + blowout flags) and list the 3 picks with the highest effective_edge_pp in the MATCHUP_MAX slate. Flag any picks whose amplifier is below 0.85 (matchup-aware downgrade candidates)."
```

**Magic Round caveat** — when R{N} is Magic Round (all 8 games at one venue), the brief's home/away splits lose their usual signal. The Trend Researcher prompt 3a should fetch the venue's actual tries-per-match history (Suncorp Stadium is typically ~8.5/match) as a sanity check.

---

## 4. Weekly choreography (when to dispatch what)

| Day | Phase | Agents dispatched | Output |
|---|---|---|---|
| **Mon** | Settle + retro | (3b) Auto-settle, (3e) Drawdown sentinel | `round_{N}_settled.md`, `drawdown_report_R{N}.md`, memory updates |
| **Mon eve** | Reflect | None — read settled report manually | Adjust mental model |
| **Tue** | Pipeline | (run pipeline yourself — no agent needed) | New `feature_store_2026.parquet`, model retrain |
| **Tue late** | Mine | (3c) Player-pair miner once a month; (3d) Calibration auditor monthly | Pattern reports |
| **Wed** | Predict | Run weekly_pipeline.py | New predictions CSV |
| **Thu morning** | Research | (3a) Late-mail scraper for R{N+1}, (3e) Drawdown sentinel, (3f) Matchup brief generator — **all 3 in parallel** | Late-mail report, drawdown report, `matchup_brief_R{N+1}.html` |
| **Thu late** | Synthesise | Main session: write `round_{N+1}_analysis.md` using all inputs (link the matchup brief at top of §6) | Round doc |
| **Fri** | Final check | (3a) Late-mail re-run 4 hours before kickoff if anything material | Updates / no-ops |

### Parallel dispatch on Thursday

The high-leverage move: on Thursday morning, dispatch **3 agents in parallel** in a single message:
1. Late-mail scraper (3a) — includes Tier 4 market fetch (devigged win prob, total tries line)
2. Drawdown sentinel (3e) — stake-sizing context, fast return
3. Matchup brief generator (3f) — the new HTML brief consumed at top of §6

This gets 3 streams of research done in roughly the wall-clock time of 1.

---

## 5. Cost vs value framework

Every agent costs context and time. Use this triage:

| Agent | Cost | Value | When |
|---|---|---|---|
| `Explore` | LOW | HIGH for codebase questions | Use freely for "where is X in the repo?" |
| `general-purpose` | MED | HIGH for multi-step research | Default for non-specialised work |
| `Trend Researcher` | MED-HIGH | HIGH for market intelligence | Once per round on Thursdays |
| `AI Engineer` | HIGH | HIGH for model changes | Once a month for substantive model work |
| `Data Engineer` | HIGH | HIGH for pipeline work | When you're adding a new data source |
| `Plan` | LOW | HIGH for design review | Before any non-trivial code change |
| `code-reviewer` | LOW | HIGH for safety | Before any commit that touches src/ |

**Rules of thumb:**
- Don't run 5+ agents on the same question — diminishing returns. 2-3 parallel max.
- Brief specialists like a smart colleague — context goes in the prompt, not the model.
- Reserve `AI Engineer` / `Data Engineer` for substantive work. They're expensive but excellent.

---

## 6. Pitfalls to avoid

1. **Hallucinated lineups.** Always pin research agents to specific URLs / DB queries. Never trust an agent's "I think Player X is playing".
2. **Stale context.** Agents don't see the main conversation. The prompt MUST include the current round number, the bet card under question, the specific picks.
3. **Over-parallelisation.** 6 agents at once → main session loses track. Use Task tool to coordinate when running >3.
4. **Bypassing leakage rules.** Every model-improvement agent prompt must include "respect CLAUDE.md §7 leakage rules; walk-forward only".
5. **Trusting websearch alone.** It misses late-breaking info. Cross-check with NRL official sources.
6. **Letting agents make stake recommendations.** Agents do research; you decide stakes. Never delegate the bet sizing.

---

## 7. Three highest-ROI agents to add THIS WEEK

If you do only 3 things from this doc, do these — in priority order:

### #1 — Auto-settle agent for R10 (deploy today)

Run prompt 3b now to formalise the R10 retro and update memory. Replaces the manual retro I did earlier and gives you a clean template for every future round.

### #2 — Late-mail scraper for R11 (deploy Thursday)

Run prompt 3a Thursday morning before you finalise R11 picks. The R10 doc would have benefitted from this — Burton and Reynolds were OUT but only because I noticed it via DB diff. A scraper would also catch *post-team-list* late mail (training-day withdrawals, etc).

### #3 — Player-pair correlation miner (deploy once, use weekly)

Run prompt 3c once now. The output is reusable for all remaining rounds. SGM construction in the R10 doc was based on intuition — this gives us quantitative correlation backing. Especially valuable for the 3 round-wide slates where pair-correlations within a single slate can amplify or dampen quad/5-fold hit rates.

---

## 8. Future-state vision (end of 2026 season)

By the end of the season, the workflow should be:
1. Pipeline runs Wed automatically.
2. 4 agents run Thursday morning in parallel (late-mail, weather, sharp money, pair-correlation cache refresh).
3. Main session synthesises the round doc in 30 min instead of 3 hours.
4. Auto-settle runs Monday, updates memory, updates equity curve, recommends stake for next round.
5. Monthly calibration audit + monthly feature ablation audit catch model drift.
6. End-state: weekly time investment drops from ~6 hours to ~1.5 hours, with strictly better picks because nothing is missed under time pressure.

That's the ROI argument for investing time now in setting up these agent prompts as checked-in templates.
