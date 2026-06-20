"""Render the restricted ATS singles card as a self-contained HTML deliverable.

This is the production weekly deliverable for 2026 betting, built around the
validated configuration (CalibratedGBM + naive edge + backs/spine + $2.50-4.50 +
flat, singles only). It deliberately replaces the older ensemble/devig/slate brief,
which the real-odds backtest showed to be -EV.

Honesty is a first-class feature here: the header carries the validation caveat
(edge is probable but unproven, ~30% chance negative) so the card can never be
mistaken for a proven 20%+ edge. Single self-contained HTML file, inline CSS,
no external dependencies.
"""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

_CAVEAT = (
    "Edge is PROBABLE but NOT statistically proven (~+11% point estimate, 90% CI "
    "≈ [-20%, +45%], ~30% chance the true ROI is negative on the current ~10-round "
    "sample). Bet REDUCED stakes (singles only) until more rounds tighten the "
    "interval. The one certain finding: the old ensemble/devig system is -EV — do not use it."
)


def _fmt_kick(utc: str) -> str:
    """Format a UTC ISO timestamp to a short readable AEST-ish label (date + time)."""
    try:
        dt = datetime.fromisoformat(str(utc).replace("Z", "+00:00"))
        return dt.strftime("%a %d %b %H:%M UTC")
    except Exception:  # noqa: BLE001
        return str(utc)


def render_card_html(
    card: pd.DataFrame,
    round_number: int,
    bankroll: float,
    settled: bool,
    config_label: str,
    provisional: bool = False,
) -> str:
    """Render the card DataFrame to a standalone HTML string.

    Parameters
    ----------
    card : pd.DataFrame
        Output of generate_restricted_card_2026.generate_card (one row per pick).
    round_number : int
        Round number.
    bankroll : float
        Bankroll used for staking.
    settled : bool
        Whether the round is settled (adds a results column + summary).
    config_label : str
        Human label of the config (model/edge/positions/odds band/stake).
    """
    total = float(card["stake"].sum()) if not card.empty else 0.0
    exposure = 100 * total / bankroll if bankroll else 0.0
    n = len(card)

    # Results (settled rounds)
    result_html = ""
    show_result = settled and "won" in card.columns and card["won"].notna().any()
    if show_result:
        payout = float((card["stake"] * card["best_odds"] * card["won"]).sum())
        profit = payout - total
        roi = 100 * profit / total if total else 0.0
        wins = int(card["won"].sum())
        cls = "pos" if profit >= 0 else "neg"
        result_html = (
            f'<div class="results {cls}">SETTLED — {wins}/{n} won · '
            f'staked ${total:,.0f} · returned ${payout:,.0f} · '
            f'profit ${profit:,.0f} · ROI {roi:+.1f}%</div>'
        )

    # Group by game (kickoff order already sorted in the generator)
    games_html = []
    for matchup, g in card.groupby("matchup", sort=False):
        kick = _fmt_kick(g["utc_start_time"].iloc[0])
        rows = []
        for _, r in g.iterrows():
            won_cell = ""
            if show_result:
                w = r.get("won")
                if pd.notna(w):
                    won_cell = (f'<td class="{"pos" if int(w) else "neg"}">'
                                f'{"WON" if int(w) else "—"}</td>')
                else:
                    won_cell = "<td></td>"
            rows.append(
                "<tr>"
                f'<td class="player">{html.escape(str(r["player"]))}</td>'
                f'<td>{html.escape(str(r["position_code"]))}</td>'
                f'<td class="num">${r["best_odds"]:.2f}</td>'
                f'<td class="book">{html.escape(str(r["book"]))}</td>'
                f'<td class="num">{r["model_p"]*100:.0f}%</td>'
                f'<td class="num">{r["naive_edge"]*100:+.1f}pp</td>'
                f'<td class="num stake">${r["stake"]:,.0f}</td>'
                f"{won_cell}"
                "</tr>"
            )
        result_th = "<th>Result</th>" if show_result else ""
        games_html.append(
            f'<div class="game"><div class="ghdr">{html.escape(str(matchup))}'
            f'<span class="kick">{kick}</span></div>'
            '<table><thead><tr><th>Player</th><th>Pos</th><th>Best $</th>'
            '<th>Book</th><th>Model</th><th>Naive edge</th><th>Stake</th>'
            f'{result_th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )

    body = "".join(games_html) if games_html else '<p class="empty">No qualifying picks this round.</p>'

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NRL 2026 R{round_number} — Restricted ATS Card</title>
<style>
  :root {{ --ink:#16181d; --muted:#6b7280; --line:#e5e7eb; --pos:#0a7d34; --neg:#b91c1c;
           --accent:#1d4ed8; --warn-bg:#fff7ed; --warn-bd:#fdba74; }}
  * {{ box-sizing:border-box; }}
  body {{ font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
          color:var(--ink); margin:0; background:#f7f8fa; }}
  .wrap {{ max-width:980px; margin:0 auto; padding:24px; }}
  h1 {{ font-size:22px; margin:0 0 2px; }}
  .sub {{ color:var(--muted); margin:0 0 16px; font-size:13px; }}
  .caveat {{ background:var(--warn-bg); border:1px solid var(--warn-bd); border-radius:8px;
             padding:12px 14px; margin:0 0 16px; font-size:13px; }}
  .caveat b {{ color:#9a3412; }}
  .summary {{ display:flex; gap:24px; flex-wrap:wrap; background:#fff; border:1px solid var(--line);
              border-radius:8px; padding:14px 16px; margin:0 0 16px; }}
  .summary div span {{ display:block; color:var(--muted); font-size:12px; }}
  .summary div b {{ font-size:18px; }}
  .results {{ border-radius:8px; padding:10px 14px; margin:0 0 16px; font-weight:600; color:#fff; }}
  .results.pos {{ background:var(--pos); }} .results.neg {{ background:var(--neg); }}
  .game {{ background:#fff; border:1px solid var(--line); border-radius:8px; margin:0 0 14px; overflow:hidden; }}
  .ghdr {{ font-weight:600; padding:10px 14px; background:#f3f4f6; border-bottom:1px solid var(--line);
           display:flex; justify-content:space-between; align-items:center; }}
  .kick {{ color:var(--muted); font-weight:400; font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; }}
  th, td {{ text-align:left; padding:8px 14px; border-bottom:1px solid #f1f2f4; }}
  th {{ font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  td.player {{ font-weight:600; }} td.book {{ color:var(--muted); }}
  td.stake {{ font-weight:600; color:var(--accent); }}
  td.pos {{ color:var(--pos); font-weight:600; }} td.neg {{ color:var(--neg); }}
  .empty {{ color:var(--muted); padding:20px; }}
  .foot {{ color:var(--muted); font-size:12px; margin-top:18px; }}
</style></head>
<body><div class="wrap">
  <h1>NRL 2026 · Round {round_number} · Restricted ATS Singles Card</h1>
  <p class="sub">{html.escape(config_label)} · generated {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}</p>
  <div class="caveat"><b>⚠ Discipline:</b> {html.escape(_CAVEAT)}</div>
  {'<div class="caveat" style="background:#fef2f2;border-color:#fca5a5"><b>⚠ PROVISIONAL LINEUPS:</b> Official team lists are not yet published. Players/positions are inferred from the books&#39; priced set and each player&#39;s LAST game — they may include rested/dropped players and miss late changes. VERIFY each pick against the official team list before betting, and re-run once lists drop (apply_manual_positions). ATS bets on non-starters are normally voided.</div>' if provisional else ''}
  {result_html}
  <div class="summary">
    <div><span>Picks</span><b>{n}</b></div>
    <div><span>Total stake</span><b>${total:,.0f}</b></div>
    <div><span>Exposure</span><b>{exposure:.1f}%</b></div>
    <div><span>Bankroll</span><b>${bankroll:,.0f}</b></div>
  </div>
  {body}
  <p class="foot">Singles only. Naive edge = model probability − (1 / best price). Positions reflect
  corrected team-list deployment. Combos held until the edge is statistically confirmed.</p>
</div></body></html>"""


_COMPREHENSIVE_CSS = """
  :root { --ink:#16181d; --muted:#6b7280; --line:#e5e7eb; --pos:#0a7d34; --neg:#b91c1c;
          --accent:#1d4ed8; --warn-bg:#fff7ed; --warn-bd:#fdba74; --spec-bg:#faf5ff; --spec-bd:#d8b4fe; }
  * { box-sizing:border-box; }
  body { font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; color:var(--ink);
         margin:0; background:#f7f8fa; }
  .wrap { max-width:1040px; margin:0 auto; padding:24px; }
  h1 { font-size:22px; margin:0 0 2px; } h2 { font-size:16px; margin:24px 0 10px; }
  h2 .tag { font-size:11px; font-weight:600; padding:2px 8px; border-radius:10px; margin-left:8px;
            vertical-align:middle; }
  .tag.core { background:#dcfce7; color:#166534; } .tag.spec { background:#f3e8ff; color:#6b21a8; }
  .tag.info { background:#e0e7ff; color:#3730a3; }
  .sub { color:var(--muted); margin:0 0 16px; font-size:13px; }
  .caveat { border-radius:8px; padding:12px 14px; margin:0 0 14px; font-size:13px;
            background:var(--warn-bg); border:1px solid var(--warn-bd); }
  .caveat.spec { background:var(--spec-bg); border-color:var(--spec-bd); }
  .caveat.prov { background:#fef2f2; border-color:#fca5a5; }
  .caveat b { color:#9a3412; }
  .summary { display:flex; gap:24px; flex-wrap:wrap; background:#fff; border:1px solid var(--line);
             border-radius:8px; padding:14px 16px; margin:0 0 8px; }
  .summary div span { display:block; color:var(--muted); font-size:12px; }
  .summary div b { font-size:18px; }
  .results { border-radius:8px; padding:10px 14px; margin:8px 0 0; font-weight:600; color:#fff; }
  .results.pos { background:var(--pos); } .results.neg { background:var(--neg); }
  .card { background:#fff; border:1px solid var(--line); border-radius:8px; margin:0 0 14px; overflow:hidden; }
  .ghdr { font-weight:600; padding:9px 14px; background:#f3f4f6; border-bottom:1px solid var(--line);
          display:flex; justify-content:space-between; align-items:center; }
  .kick { color:var(--muted); font-weight:400; font-size:12px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:left; padding:7px 14px; border-bottom:1px solid #f1f2f4; }
  th { font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }
  td.num { text-align:right; font-variant-numeric:tabular-nums; }
  td.player { font-weight:600; } td.book { color:var(--muted); }
  td.stake { font-weight:600; color:var(--accent); }
  td.pos { color:var(--pos); font-weight:600; } td.neg { color:var(--neg); }
  .multi { padding:12px 14px; border-bottom:1px solid var(--line); }
  .multi:last-child { border-bottom:none; }
  .multi .mh { display:flex; justify-content:space-between; font-weight:600; }
  .multi .legs { color:#374151; font-size:13px; margin:4px 0; }
  .multi .meta { color:var(--muted); font-size:12px; }
  .edge-neg { color:var(--neg); } .edge-pos { color:var(--pos); }
  .empty { color:var(--muted); padding:16px; }
  .foot { color:var(--muted); font-size:12px; margin-top:18px; }
"""


def _singles_games(card: pd.DataFrame, show_result: bool, with_stake: bool) -> str:
    games = []
    for matchup, g in card.groupby("matchup", sort=False):
        kick = _fmt_kick(g["utc_start_time"].iloc[0])
        rows = []
        for _, r in g.iterrows():
            cells = (
                f'<td class="player">{html.escape(str(r["player"]))}</td>'
                f'<td>{html.escape(str(r["position_code"]))}</td>'
                f'<td class="num">${r["best_odds"]:.2f}</td>'
                f'<td class="book">{html.escape(str(r["book"]))}</td>'
                f'<td class="num">{r["model_prob"]*100:.0f}%</td>'
                f'<td class="num">{r["naive_edge"]*100:+.1f}pp</td>'
            )
            if with_stake:
                cells += f'<td class="num stake">${r["stake"]:,.0f}</td>'
            if show_result and "won" in card.columns and pd.notna(r.get("won")):
                w = int(r["won"])
                cells += f'<td class="{"pos" if w else "neg"}">{"WON" if w else "—"}</td>'
            elif show_result:
                cells += "<td></td>"
            rows.append(f"<tr>{cells}</tr>")
        sh = "<th>Stake</th>" if with_stake else ""
        rh = "<th>Result</th>" if show_result else ""
        games.append(
            f'<div class="card"><div class="ghdr">{html.escape(str(matchup))}'
            f'<span class="kick">{kick}</span></div>'
            '<table><thead><tr><th>Player</th><th>Pos</th><th>Best $</th><th>Book</th>'
            f'<th>Model</th><th>Naive edge</th>{sh}{rh}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )
    return "".join(games)


def render_comprehensive_html(
    core: pd.DataFrame, board: pd.DataFrame, multis: list, round_number: int,
    bankroll: float, settled: bool, provisional: bool = False,
) -> str:
    """Render the comprehensive round card: core singles + multis + full board."""
    show_result = settled and not core.empty and "won" in core.columns and core["won"].notna().any()
    core_total = float(core["stake"].sum()) if not core.empty else 0.0
    multi_total = sum(m["stake"] for m in multis)
    exposure = 100 * (core_total + multi_total) / bankroll if bankroll else 0.0

    # Settled summary across core singles
    result_html = ""
    if show_result:
        payout = float((core["stake"] * core["best_odds"] * core["won"]).sum())
        profit = payout - core_total
        roi = 100 * profit / core_total if core_total else 0.0
        cls = "pos" if profit >= 0 else "neg"
        result_html = (f'<div class="results {cls}">CORE SINGLES SETTLED — '
                       f'{int(core["won"].sum())}/{len(core)} won · profit ${profit:,.0f} · '
                       f'ROI {roi:+.1f}%</div>')

    core_html = (_singles_games(core, show_result, with_stake=True) if not core.empty
                 else '<p class="empty">No core singles qualified this round.</p>')
    board_html = (_singles_games(board, show_result, with_stake=False) if not board.empty
                  else '<p class="empty">No board picks this round.</p>')

    # Multis
    multi_blocks = []
    for m in multis:
        legs = " + ".join(f'{html.escape(l["player"])} ({l["odds"]:.2f})' for l in m["legs"])
        edge_cls = "edge-pos" if m["combo_edge"] >= 0 else "edge-neg"
        won_html = ""
        if settled and "won" in m:
            won_html = (f' · <b class="{"edge-pos" if m["won"] else "edge-neg"}">'
                        f'{"WON $"+format(m["payout"],",.0f") if m["won"] else "lost"}</b>')
        multi_blocks.append(
            f'<div class="multi"><div class="mh"><span>{html.escape(m["name"])} '
            f'· {len(m["legs"])} legs @ ${m["combo_odds"]:.1f}</span>'
            f'<span class="stake">${m["stake"]:,.0f}</span></div>'
            f'<div class="legs">{legs}</div>'
            f'<div class="meta">{html.escape(m["blurb"])} · model P(all)={m["combo_prob"]*100:.1f}% · '
            f'combo edge <span class="{edge_cls}">{m["combo_edge"]*100:+.1f}pp</span>{won_html}</div></div>'
        )
    multis_html = ("".join(multi_blocks) if multi_blocks
                   else '<p class="empty">No multis (need ≥2 qualifying cross-game legs).</p>')

    prov_html = ('<div class="caveat prov"><b>⚠ PROVISIONAL LINEUPS:</b> Official team lists not yet '
                 'published — players/positions inferred from the books&#39; priced set + each player&#39;s '
                 'last game. Verify before betting; re-run once lists drop.</div>') if provisional else ''

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NRL 2026 R{round_number} — Round Card</title>
<style>{_COMPREHENSIVE_CSS}</style></head>
<body><div class="wrap">
  <h1>NRL 2026 · Round {round_number} · Full Round Card</h1>
  <p class="sub">CalibratedGBM · naive edge · generated {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}</p>
  <div class="caveat"><b>⚠ Discipline:</b> {html.escape(_CAVEAT)}</div>
  {prov_html}
  <div class="summary">
    <div><span>Core singles</span><b>{len(core)}</b></div>
    <div><span>Core stake</span><b>${core_total:,.0f}</b></div>
    <div><span>Multis stake</span><b>${multi_total:,.0f}</b></div>
    <div><span>Total exposure</span><b>{exposure:.1f}%</b></div>
    <div><span>Bankroll</span><b>${bankroll:,.0f}</b></div>
  </div>
  {result_html}

  <h2>Core Singles <span class="tag core">BET THIS — +EV play</span></h2>
  {core_html}

  <h2>Round-Wide Multis <span class="tag spec">SPECULATIVE — small stakes only</span></h2>
  <div class="caveat spec"><b>⚠ Multis are not a validated +EV play.</b> Combining legs multiplies the
  bookmaker margin and the unproven-edge risk; a negative combo edge below means the market is priced
  against you. These are lottery-ticket overlays at tiny stakes — the core singles are the real bet.</div>
  <div class="card">{multis_html}</div>

  <h2>Full Board <span class="tag info">all eligible picks with positive edge</span></h2>
  {board_html}

  <p class="foot">Naive edge = model probability − (1 / best price). Multi combined probability assumes
  cross-game independence (one leg per game). Positions reflect corrected/last-known team-list deployment.</p>
</div></body></html>"""


def _form_dots(rate) -> str:
    """5-dot recent-form indicator from a 0-1 rolling try rate."""
    if rate is None or pd.isna(rate):
        return '<span class="muted">–</span>'
    filled = int(round(max(0.0, min(1.0, float(rate))) * 5))
    return f'<span class="dots">{"●" * filled}<span class="o">{"○" * (5 - filled)}</span></span>'


def _game_environment(rows: pd.DataFrame) -> str:
    """One-line game environment: expected team tries each side + favourite."""
    if "is_home" not in rows.columns or "expected_team_tries_5" not in rows.columns:
        return ""
    home = rows[rows["is_home"] == 1]["expected_team_tries_5"].dropna()
    away = rows[rows["is_home"] == 0]["expected_team_tries_5"].dropna()
    if home.empty or away.empty:
        return ""
    eh, ea = float(home.mean()), float(away.mean())
    home_team = str(rows[rows["is_home"] == 1]["home"].iloc[0]) if "home" in rows.columns else "Home"
    away_team = str(rows[rows["is_home"] == 0]["away"].iloc[0]) if "away" in rows.columns else "Away"
    fav = home_team if eh >= ea else away_team
    parts = [f'exp tries <b>{eh:.1f}</b> v <b>{ea:.1f}</b> (total {eh + ea:.1f})',
             f'{html.escape(fav)} favoured to outscore']
    return '<div class="envhdr">' + ' · '.join(parts) + '</div>'


def render_round_slate_html(
    slates: list, games: list, round_number: int, bankroll: float,
    settled: bool, provisional: bool = False, recommended: dict | None = None,
) -> str:
    """Render the 4 round-wide slates + per-game scoring rankings (tonight first)."""
    recommended = recommended or {}
    prov_html = ('<div class="caveat prov"><b>⚠ PROVISIONAL LINEUPS:</b> Verify each player against '
                 'the official team list before betting; ATS bets on non-starters are normally voided.</div>'
                 ) if provisional else ''

    # --- Slates ---
    slate_blocks = []
    for s in slates:
        legs = "".join(
            f'<tr><td class="player">{html.escape(str(l["player"]))}</td>'
            f'<td class="muted">{html.escape(str(l["matchup"]))}</td>'
            f'<td>{html.escape(str(l["position"]))}</td>'
            f'<td class="num">${l["odds"]:.2f}</td>'
            f'<td class="book">{html.escape(str(l["book"]))}</td>'
            f'<td class="num">{l["model_prob"]*100:.0f}%</td>'
            f'<td class="num">{l["edge"]*100:+.1f}pp</td>'
            + (f'<td class="{"pos" if l.get("won")==1 else "neg"}">{"✓" if l.get("won")==1 else "—"}</td>'
               if settled and "won" in l else "")
            + "</tr>"
            for l in s["legs"]
        )
        ge_str = " · ".join(f"P(≥{k})={v*100:.0f}%" for k, v in s["ge"].items())
        res = ""
        if settled and "hits" in s:
            cls = "edge-pos" if s.get("full_won") else "edge-neg"
            res = (f' · <b class="{cls}">{s["hits"]}/{s["n"]} hit'
                   f'{" — SLATE WON" if s.get("full_won") else ""}</b>')
        rh = "<th>✓</th>" if (settled and any("won" in l for l in s["legs"])) else ""
        slate_blocks.append(
            f'<div class="card"><div class="ghdr">{html.escape(s["name"])} '
            f'<span class="kick">{s["n"]} legs @ ${s["combined_odds"]:,.0f} · '
            f'model P(all)={s["p_all"]*100:.1f}% · stake ${s["stake"]:,.0f}</span></div>'
            f'<div class="multi"><div class="meta">{html.escape(s["blurb"])} · {ge_str}{res}</div></div>'
            '<table><thead><tr><th>Player</th><th>Game</th><th>Pos</th><th>Best $</th>'
            f'<th>Book</th><th>P(try)</th><th>Edge</th>{rh}</tr></thead>'
            f'<tbody>{legs}</tbody></table></div>'
        )
    slates_html = "".join(slate_blocks) if slate_blocks else '<p class="empty">No slates built.</p>'

    # --- Recommended value picks (for summary + BET badges) ---
    BACKS_SPINE_POS = {"FB", "WG", "CE", "FE", "HB"}
    rec_details = []
    for g in games:
        for _, r in g["rows"].iterrows():
            key = (int(r["match_id"]), int(r["player_id"]))
            if key in recommended:
                rec_details.append((r, recommended[key]))
    rec_details.sort(key=lambda x: -float(x[0]["naive_edge"]))
    rec_total = sum(stake for _, stake in rec_details)

    # --- Per-game rankings (tonight first) ---
    game_blocks = []
    for i, g in enumerate(games):
        kick = _fmt_kick(g["kickoff"])
        tonight = ' <span class="tag core">FIRST UP</span>' if i == 0 else ""
        grows = g["rows"]
        env = _game_environment(grows)

        likely = grows.loc[grows["model_prob"].idxmax()] if not grows.empty else None
        elig = grows[grows["position_code"].isin(BACKS_SPINE_POS) & grows["best_odds"].between(2.5, 4.5)]
        value = elig.loc[elig["naive_edge"].idxmax()] if not elig.empty else None
        callouts = []
        if likely is not None:
            callouts.append(
                f'<div class="callout">🎯 <b>Most likely</b> {html.escape(str(likely["player"]))} '
                f'· {likely["model_prob"]*100:.0f}% · ${likely["best_odds"]:.2f}</div>')
        if value is not None and float(value["naive_edge"]) > 0:
            vkey = (int(value["match_id"]), int(value["player_id"]))
            bet = f' <span class="bet">✅ ${recommended[vkey]:.0f}</span>' if vkey in recommended else ""
            callouts.append(
                f'<div class="callout value">💰 <b>Best value</b> {html.escape(str(value["player"]))} '
                f'· {value["model_prob"]*100:.0f}% · ${value["best_odds"]:.2f} · '
                f'{value["naive_edge"]*100:+.1f}pp{bet}</div>')
        callouts_html = f'<div class="callouts">{"".join(callouts)}</div>' if callouts else ""

        rows = []
        for _, r in grows.iterrows():
            key = (int(r["match_id"]), int(r["player_id"]))
            is_rec = key in recommended
            badge = f'<span class="bet">✅ ${recommended[key]:.0f}</span>' if is_rec else ""
            ha = "H" if r.get("is_home") == 1 else "A"
            form = _form_dots(r.get("rolling_try_rate_5"))
            nb = r.get("n_bookmakers_offering")
            nb_s = f'{int(nb)}' if pd.notna(nb) else "–"
            shop = " 🛒" if (pd.notna(r.get("best_vs_median_odds")) and float(r["best_vs_median_odds"]) >= 1.10) else ""
            edge = float(r["naive_edge"]); ecls = "edge-pos" if edge >= 0 else "muted"
            won = ""
            if settled and "won" in grows.columns and pd.notna(r.get("won")):
                w = int(r["won"]); won = f'<td class="{"pos" if w else "neg"}">{"✓" if w else "—"}</td>'
            elif settled:
                won = "<td></td>"
            rows.append(
                f'<tr class="{"rec" if is_rec else ""}"><td class="num muted">{len(rows)+1}</td>'
                f'<td class="player">{html.escape(str(r["player"]))}{badge}</td>'
                f'<td>{html.escape(str(r["position_code"]))} <span class="ha">{ha}</span></td>'
                f'<td class="num"><b>{r["model_prob"]*100:.1f}%</b></td>'
                f'<td class="num">{form}</td>'
                f'<td class="num">${r["best_odds"]:.2f}</td>'
                f'<td class="book">{html.escape(str(r["book"]))} <span class="muted">({nb_s}){shop}</span></td>'
                f'<td class="num {ecls}">{edge*100:+.1f}pp</td>{won}</tr>'
            )
        rh = "<th>✓</th>" if settled else ""
        game_blocks.append(
            f'<div class="card"><div class="ghdr">{html.escape(str(g["matchup"]))}{tonight}'
            f'<span class="kick">{kick}</span></div>{env}{callouts_html}'
            '<table><thead><tr><th>#</th><th>Player</th><th>Pos</th><th>P(try)</th>'
            f'<th>Form</th><th>Best $</th><th>Book</th><th>Edge</th>{rh}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )
    games_html = "".join(game_blocks)

    # --- Top summary bar ---
    top3 = "".join(
        f'<span class="picks">{html.escape(str(r["player"]))} '
        f'({html.escape(str(r["matchup"]).split(" v ")[0][:3])}) ${r["best_odds"]:.2f} '
        f'{r["naive_edge"]*100:+.0f}pp</span>'
        for r, _ in rec_details[:3]
    )
    summary_html = (
        '<div class="sumbar">'
        f'<div><div class="lbl">Round</div><div class="big">{round_number}</div></div>'
        f'<div><div class="lbl">Games</div><div class="big">{len(games)}</div></div>'
        f'<div><div class="lbl">Value picks</div><div class="big">{len(rec_details)}</div></div>'
        f'<div><div class="lbl">Suggested stake</div><div class="big">${rec_total:,.0f}</div></div>'
        f'<div style="flex:1"><div class="lbl">Top picks</div>{top3 or "<span class=picks>—</span>"}</div>'
        '</div>'
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NRL 2026 R{round_number} — Round Card</title>
<style>{_COMPREHENSIVE_CSS}
  td.muted, span.muted {{ color:var(--muted); }}
  .sumbar {{ display:flex; gap:22px; flex-wrap:wrap; align-items:center; background:#0f172a; color:#fff;
             border-radius:8px; padding:14px 18px; margin:0 0 16px; }}
  .sumbar .lbl {{ font-size:11px; color:#94a3b8; text-transform:uppercase; letter-spacing:.04em; }}
  .sumbar .big {{ font-size:20px; font-weight:700; }}
  .sumbar .picks {{ display:inline-block; font-size:12px; color:#cbd5e1; margin-right:14px; }}
  .envhdr {{ padding:7px 14px; background:#eef2ff; border-bottom:1px solid var(--line); font-size:12px; color:#3730a3; }}
  .callouts {{ display:flex; gap:10px; flex-wrap:wrap; padding:10px 14px; border-bottom:1px solid var(--line); }}
  .callout {{ font-size:12px; padding:6px 10px; border-radius:6px; background:#f8fafc; border:1px solid var(--line); }}
  .callout.value {{ background:#ecfdf5; border-color:#a7f3d0; }}
  .bet {{ background:#16a34a; color:#fff; font-size:10px; font-weight:700; padding:1px 6px; border-radius:4px; margin-left:6px; }}
  .dots {{ letter-spacing:1px; color:#16a34a; font-size:12px; }} .dots .o {{ color:#d1d5db; }}
  .ha {{ font-size:10px; color:var(--muted); border:1px solid var(--line); border-radius:3px; padding:0 3px; margin-left:4px; }}
  tr.rec {{ background:#f0fdf4; }}
</style></head>
<body><div class="wrap">
  <h1>NRL 2026 · Round {round_number} · Slates + Scoring Rankings</h1>
  <p class="sub">CalibratedGBM · naive edge · generated {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}</p>
  {summary_html}
  <div class="caveat"><b>⚠ Discipline:</b> {html.escape(_CAVEAT)}</div>
  {prov_html}

  <h2>Round-Wide Slates <span class="tag spec">SPECULATIVE — one player per game, small stakes</span></h2>
  <div class="caveat spec"><b>⚠ Slates/multis are not a validated +EV play.</b> Each added leg compounds
  another book&#39;s margin; treat as small-stake lottery tickets. Singles in the per-game tables are the
  cleaner expression of the model.</div>
  {slates_html}

  <h2>Per-Game Scoring Rankings <span class="tag info">every priced player by model P(try)</span></h2>
  {games_html}

  <p class="foot">P(try) = model probability the player scores at least one try. Naive edge = P(try) −
  (1 / best price); positive = model rates them above the market. Tonight&#39;s game shown first.</p>
</div></body></html>"""
