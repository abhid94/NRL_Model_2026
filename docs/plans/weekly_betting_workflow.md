# Weekly Betting Workflow (2026) — Production Runbook

> **Status (Jun 2026):** The CalGBM + naive-edge restricted singles card is the production
> deliverable. The old ensemble + devigged-edge weekly brief (slates/amplifier) is
> **DEPRECATED — it is −EV on real bookmaker prices (−10% to −21% in the real-odds backtest).**
> Do not bet from it.

## Honest edge status (read before betting)

The real-odds backtest (`scripts/run_real_odds_backtest_2026.py`) resolves every bet against
actual `bookmaker_odds_2026` prices. Findings:

- **Certain:** the ensemble + devigged-edge approach is reliably **−EV**. Stop using it.
- **Probable but UNPROVEN:** CalibratedGBM + **naive edge** (`model_prob − 1/best_odds`),
  backs/spine, $2.50–4.50, flat singles is **~+11%** point estimate — but the 90% CI is
  ≈ **[−20%, +45%]** with a **~30% chance the true ROI is negative** (only ~10 rounds / 50–120
  bets). ⇒ **Bet REDUCED stakes (~1/3 unit), singles only, no combos**, until more rounds
  tighten the interval.

Re-check the confidence interval every few rounds:
```
python3 scripts/run_real_odds_backtest_2026.py --fast --validate
```
Scale stakes up only once `P(ROI<0)` drops materially (target < ~10%).

## Weekly steps (run when the upcoming round is published, ~2–3 days pre-game)

1. **Pull team lists + odds** (weekly pipeline ingestion; needs the round published).
   The scraper now auto-enriches positions from nrl.com.
2. **Confirm positions** (live-money gate — never let a scrape miss silently become a jersey guess):
   ```
   python3 scripts/apply_manual_positions.py --round <N> --template   # writes editable CSV
   #   edit data/manual_overrides/positions_2026_R<N>.csv if any position is wrong
   python3 scripts/apply_manual_positions.py --round <N>               # applies + diff report
   ```
3. **Generate the card + HTML deliverable:**
   ```
   python3 scripts/generate_restricted_card_2026.py --round <N> \
       --bankroll <YOUR_BANKROLL> --flat-stake <~1/3 unit> \
       --html data/backtest_results/restricted_card_R<N>.html \
       --output data/backtest_results/restricted_card_R<N>.csv
   ```
4. **Place singles only** at the listed best book/price. Skip any pick where the price has
   moved below the listed odds (the naive edge is gone).
5. **After the round** (settled): re-run step 3 for that round to log results, and re-run
   `--validate` periodically.

## Settled-round backfill (already done for R1–14)

```
python3 scripts/backfill_positions_from_player_stats.py --year 2026     # realized positions
```

## Key files

| Purpose | File |
|---|---|
| Real-odds backtest / bake-off / validation | `scripts/run_real_odds_backtest_2026.py` (`--grid`, `--validate`) |
| Weekly card + HTML deliverable | `scripts/generate_restricted_card_2026.py` |
| HTML rendering | `src/reporting/restricted_card_html.py` |
| Manual position gate | `scripts/apply_manual_positions.py` |
| Settled-round position backfill | `scripts/backfill_positions_from_player_stats.py` |
| Position normalizer | `src/config.py` (`position_code_from_label`) |

## What changed vs the old pipeline

- Model: production ensemble → **CalibratedGBM** (better calibrated on 2026).
- Edge: devigged → **naive** (`model_prob − 1/best_odds`).
- Card: 4 slates + amplifier + combos → **restricted singles only**, reduced stakes.
- Positions: jersey guess → **real deployment** (backfill + nrl.com enricher + manual gate).
