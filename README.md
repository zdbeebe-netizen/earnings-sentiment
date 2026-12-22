# Earnings release sentiment: LLM vs. word list

When a company reports earnings, the stock can move 10% or more in a day, and the press release is the first thing the market reads. I wanted to see whether an LLM could read that release the way an analyst would and tell which way the stock was going to move, and whether it does any better than the dictionary method that finance research has used for the past decade.

I collected 966 quarterly earnings press releases from 60 large-cap US stocks (2023-2026) from SEC EDGAR, scored each one with an LLM (Claude Haiku 5.5) and with the Loughran-McDonald finance word list, and tested whether either score predicts the stock's return relative to SPY.

The full analysis is in [`analysis.ipynb`](analysis.ipynb).

![Cumulative return around the release](charts/car_paths.png)

## Results

| | LLM forecast | Word list |
|---|---|---|
| 5-day IC | 0.23 (t 6.8) | -0.07 (t -1.9) |
| 5-day IC, starting after day 0 | 0.09 (t 2.3) | -0.08 (t -2.2) |
| Top-minus-bottom quintile, 5 days after day 0 | +0.9% | -1.0% |

IC is the rank correlation between a score and the stock's return minus SPY, computed within each quarter and averaged over 16 quarters.

The LLM does much better than counting words. Its score lines up with the stock's next-day reaction in every one of the 16 quarters. The word list is slightly negative, which surprised me at first, but it makes sense: companies write their own releases, so almost all of them sound positive. A release can say "record revenue" and "lowered full-year outlook" in the same paragraph, and counting words can't tell which one matters. The LLM can.

Most of that edge is the day-0 move, though. Most companies report after the close, so the stock jumps at the next open before anyone could trade on it. When I start measuring at the close of day 0 instead, the LLM's IC drops to about 0.09. That's still significant, and it fits with post-earnings drift (prices keep moving in the direction of the news for a few days), but it's gone by 20 days.

I also checked whether the model might just remember how these stocks reacted, since some of this period could be in its training data. On the most recent six months only, its overall forecast is no longer significant. But two specific things it pulls out of the text, whether guidance was raised or lowered and whether results beat or missed, still are. So asking the model for concrete facts held up better than asking for its overall opinion.

## How it works

1. `src/fetch_data.py` downloads every 8-K with Item 2.02 (earnings results) from EDGAR, keeps the press release (Exhibit 99.1), and computes returns minus SPY. Day 0 is the first trading session after the filing's timestamp, so there's no look-ahead.
2. `src/score.py` sends each release to Claude and gets back JSON (tone, guidance, beat/miss, a -5 to +5 forecast, a rationale), and scores it with the word list.
3. `src/analyze.py` has the statistics: quarterly rank IC, quintile sorts, long/short spreads.
4. `analysis.ipynb` walks through the results.

## Limitations

- I picked 60 of today's largest companies, so anything that shrank or got delisted since 2023 isn't in the sample (survivorship bias).
- The model might remember some outcomes. The recent-period test helps, but the cleanest version would use only releases after its training cutoff.
- "Beat" and "miss" should really be measured against analyst estimates, which I didn't have. The model is judging from the company's own wording.
- 16 quarters and 60 stocks is a small sample.
- The long/short numbers ignore trading costs, so they test the signal, not a strategy you could actually run.

Next things I'd try: adding consensus estimates, testing smaller companies (where the market might be slower to react), and scoring earnings call transcripts as well as press releases.

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The notebook runs from the saved data in `data/` without an API key. To rebuild everything from scratch, put `ANTHROPIC_API_KEY=...` and `SEC_USER_AGENT="Your Name you@email.com"` in a `.env` file and run:

```bash
./run_all.sh
```
