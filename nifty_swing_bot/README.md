# NIFTY 50 ICT/SMC Bullish Swing Trading Bot

A local, long-only research and signal-generation tool for NIFTY 50 swing
trading, built on an ICT/Smart-Money-Concepts model (liquidity sweeps,
displacement, MSS/CHOCH/BOS, FVG/Order Blocks/Breakers, Fibonacci
confluence). It scans, scores, backtests, and monitors — it does **not**
guarantee profits, a winning percentage, or a fixed number of trades per
month. If no A+/A setup exists, it says so: `NO A+ SETUP - NO TRADE`.

> **HISTORICAL BACKTEST RESULT - NOT A GUARANTEE OF FUTURE PERFORMANCE.**
> This is a research and signal-generation system, not investment advice.

## Quick start

```bash
cd nifty_swing_bot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # fill in intraday source / broker creds if you have them
set PYTHONIOENCODING=utf-8  # Windows only (see "Windows notes" below)

cd ..                                   # tests need the repository root
python -m pytest nifty_swing_bot        # run the unit test suite
streamlit run nifty_swing_bot/app.py    # launch the dashboard
```

## Deploy as a live website (Render)

`render.yaml` at the repo root turns this into a hosted dashboard, the same
way a site like a Streamlit-on-Render deployment works:

1. Push this repo to GitHub (the `claude/swing-trading-bot-4wvq81` branch,
   or merge it to your default branch first).
2. On [render.com](https://render.com): **New +** → **Blueprint** → connect
   the repo. Render reads `render.yaml` automatically and proposes one web
   service, `nifty50-swing-bot-dashboard`.
3. Click **Apply**. First build takes a few minutes (installing
   pandas/streamlit/matplotlib/jugaad-data/openchart). When it's done you
   get a public URL like `https://nifty50-swing-bot-dashboard.onrender.com`.
4. Optional: in the service's **Environment** tab, add real broker
   credentials (`KITE_API_KEY` etc.) if you set `INTRADAY_DATA_SOURCE=broker_api`
   — those are declared with `sync: false` in `render.yaml` so Render never
   asks you to commit them.

Two things worth knowing about the free plan specifically:
- It **spins down after ~15 minutes idle** and cold-starts slowly (30-60s)
  on the next visit — normal Render free-tier behavior, not a bug. Set
  `plan: starter` in `render.yaml` for an always-on instance.
- The filesystem is **ephemeral** — the SQLite DB and any saved
  screenshots/exports reset on every redeploy or restart. Fine for a live
  viewer/demo; if you need history to persist, attach a Render Disk or an
  external Postgres and point `database/db.py` at it.

I verified the exact `buildCommand`/`startCommand` from `render.yaml` by
running them for real, from the repo root, and confirming the server
answers `HTTP 200` on `/` — this caught a real deploy-breaking bug before
you'd hit it: setting Render's `rootDir` to `nifty_swing_bot/` (so it runs
`app.py` from inside that folder) makes every `from nifty_swing_bot import
...` fail with `ModuleNotFoundError`, because those absolute imports only
resolve when the repo root — not the `nifty_swing_bot/` folder itself — is
on the Python path. `render.yaml` deliberately keeps `rootDir` unset and
references `nifty_swing_bot/app.py` and `nifty_swing_bot/requirements.txt`
by path instead. It also does **not** rely on `nifty_swing_bot/.streamlit/
config.toml` being auto-discovered (verified that it isn't, once CWD is
the repo root rather than `nifty_swing_bot/`) — the headless/CORS/XSRF
settings that file carries for local dev are passed as explicit `--server.*`
CLI flags in `startCommand` instead, so the deployed site doesn't silently
lose them.

## Data sources — read this before trusting any 4H/1H result

Monthly/Weekly/Daily candles come from `jugaad-data` (NSE bhavcopy, EOD
only). That's sufficient for those three timeframes and is what the
Monthly→Weekly→Daily context and the 3-5 year backtest run on.

**4H/1H candles require genuine intraday history**, which the EOD source
does *not* provide. This project deliberately does **not** fake 4H/1H bars
by resampling daily candles — Section 2A of the spec forbids it because it
would silently produce meaningless bars and overstate backtest quality.
Instead:

- `INTRADAY_DATA_SOURCE=openchart` (default) pulls 1-minute history via
  [OpenChart](https://github.com/marketcalls/openchart) and resamples it
  locally into 4H/1H bars anchored to the real NSE session (09:15-15:30
  IST) — see `data/intraday_downloader.py` for the exact bin boundaries
  (they are irregular by design: the session doesn't divide evenly into
  4-hour blocks).
- `INTRADAY_DATA_SOURCE=broker_api` expects you to wire up your own
  broker's historical API (Kite Connect / Upstox / Angel One) in
  `data/intraday_downloader.py` using credentials from `.env`. No broker
  credentials ship with this project.
- `INTRADAY_DATA_SOURCE=unavailable` disables 4H/1H entirely. The pipeline
  still runs Monthly/Weekly/Daily analysis and will stop at `MSS_CONFIRMED`
  / `WAITING_FOR_FVG`, explicitly reporting why it can't reach an entry
  signal, rather than guessing.

Every dashboard page and backtest report that touches 4H/1H shows which
source was used and the actual date range available, so a partial-history
run is never mistaken for a full 3-5 year 4H/1H backtest.

**Network access**: both `jugaad-data` and `OpenChart` need outbound
internet access to NSE. If that isn't available in your environment, the
app falls back to any locally cached data (`data/cache/*.csv`) and
otherwise reports clearly that live data couldn't be fetched — it never
fabricates candles.

## Agent Debate

The **Agent Debate** page freezes one market snapshot and runs four rounds on it:

1. The Bullish and Bearish analysts report at the same time and never see each
   other's work. The Technical, Liquidity, News, Order Flow and Risk
   specialists read the same snapshot.
2. Each analyst challenges the other's claims.
3. Each defends or concedes. A missing or invalid answer counts as conceded.
4. The Decision Maker returns BUY, SELL, WAIT or NO TRADE.

The verdict comes from the coded checks in `debate/decision.py`: current
prices, a clear winner, a verified entry within reach, no specialist against
it, a stop at least 3 ATR away, and risk/reward of at least 1:2. Only BUY can be
traded, and a stock must lead the NIFTY 50 by 10 points over 12 months, leaving
out the latest month. Failing any check, or an agent failing in
any round, means NO TRADE. If only the entry trigger is missing, it is WAIT. A
Claude judge can make the verdict more cautious, never less. Nothing places an
order.

- **Not available yet.** News, FII/DII, delivery and order flow have no
  connected source. The News and Order Flow specialists say so and take no
  side, and confidence is capped at 70.
- **Evidence.** Code computes every fact from Upstox daily candles (weekly
  bars are built from them, 15-minute is optional) and numbers it. Agents
  cite those numbers. `debate/validation.py` drops a claim that cites
  nothing, states a figure its evidence does not contain, or leans on data
  nobody supplied, such as order flow or FII/DII.
- **Coverage.** The stocks in `debate/seed_instruments.csv` on NSE or BSE,
  plus NIFTY, BANKNIFTY and SENSEX. An ISIN changes after a split, and the
  row then needs updating: Upstox answers "Invalid Instrument key".
- **Engines.** `DEBATE_ENGINE=rules` (default) uses fixed evidence weights and
  needs no key. `DEBATE_ENGINE=claude` needs `ANTHROPIC_API_KEY` and is billed
  per run. Claude Opus 5.6 needs 30-day data retention on the API account.
- **Confidence** is the share of weighted evidence on that side. It is not a
  probability of profit.
- **Track record.** No edge is proven. The rules were chosen on 2012 to 2018
  prices and checked on 2019 to 2022 (62 trades, +0.41R each, but 0.14R worse
  than the average stock bought the same day). Replayed once from December 2023
  to December 2026 they made 32 trades: 31% winners, -0.13R each after costs
  (95% range -0.60R to +0.42R), against -0.05R for random entries. The first
  rule set lost 0.36R a trade over 325 trades. Those three years have now been
  used twice, so a further rule change needs new prices to test it. Claude's
  verdicts have not been backtested.
- **Audit.** Each run is saved in SQLite (`debate_runs`, `debate_reports`,
  `debate_logs`) with its candles and a SHA-256 of the snapshot.
- **Data terms.** Upstox allows its market data for your own private use only.
  Do not open this page to other people without a licensed data vendor.

The pages around it:

- **Debate Scanner** debates every symbol with the rule-based agents, lists the
  verdicts, and shows the nearest liquidity pools for each symbol.
- **Debate Watchlist** keeps your symbols with their latest verdict.
- **Debate Performance** shows backtests and follows your saved BUY and SELL
  verdicts. `python -m nifty_swing_bot.debate.backtest --years 3` replays every
  symbol after each close; it takes about half an hour on four cores. The
  results stay in your local database. `debate/backtest.py` states the trading rules.
- **Agent Settings** chooses rules or Claude and overrides `.env`.
- **Data Sources** tests the price source and lists what is not connected.

History before an overnight price jump of 20% or more is left out, because it
is almost always a demerger or split that the data does not adjust for.

`DEBATE_LIVE=1 python -m pytest nifty_swing_bot/tests/test_debate_live.py`
runs whole debates on real prices.

## Architecture

```
nifty_swing_bot/
├── app.py                 Streamlit dashboard (18 pages)
├── config.py               every threshold, single source of truth
├── data/                   EOD + intraday downloaders, cleaning/validation
├── debate/                 agent debate: evidence, agents, validation, audit
├── strategy/                the ICT/SMC engine (one function per concept)
│   └── signal_engine.py    orchestrates the full pipeline; used by BOTH
│                           backtest and live (never two rule sets)
├── backtest/                 walk-forward engine, gap-aware execution,
│                            metrics, Excel/CSV reporting
├── live/                    live monitor state machine + alerting
├── charts/                  candlestick + annotated setup screenshots
├── database/                SQLite schema/persistence
└── tests/                    pytest suite
```

The **one rule that holds the whole system together**: every
liquidity/swing/FVG/OB object carries a `confirmed_at` (or `created_at`)
timestamp, and every lookup filters on `confirmed_at <= as_of`. That's the
entire no-lookahead mechanism — `strategy/signal_engine.evaluate_symbol()`
is called once per day by the backtester (walking `as_of` forward) and
once per refresh by the live monitor (`as_of` = latest bar), with
identical logic either way (Section 27/47).

## What "NO A+ SETUP - NO TRADE" means

The scanner does not force a fixed number of trades. A setup must clear
every gate in order: HTF liquidity → confirmed SSL sweep → real
reclaim/rejection → objective displacement → confirmed MSS with
displacement → a 4H FVG/OB formed → 1H confirmation obeying the
same-candle rule (Section 28A: an entry zone touched on the very candle
that confirmed it does **not** count; the tap must happen on a later
candle) → RR ≥ 1:2 → score ≥ 80/100 (grade A or A+). Anything short of
that is logged as `WATCHLIST` or `NO_TRADE` with the specific reason, never
silently dropped.

## Known limitations / honest gaps

- **Trade management uses daily bars.** Entries are 1H-confirmed, but
  once a position is open, `backtest/execution.py` walks forward on daily
  OHLC to check SL/TP (this is a multi-day swing system; simulating every
  intraday tick for the life of the trade was out of scope). This is
  documented, not hidden.
- **Order Block / Breaker detection** uses a defensible but simplified
  reading of ICT concepts (see docstrings in `strategy/order_block.py` and
  `strategy/breaker.py`) — there is no single universally agreed
  mechanical definition of these concepts, so the implementation is
  explicit about the rule it applies.
- **Correlation control** (`strategy/config.CORRELATION_CONTROL_ENABLED`)
  uses a rolling Pearson correlation of daily returns; it's a reasonable
  proxy, not a portfolio risk model.
- **No SMS/email delivery ships by default** (`live/alerts.py` logs to
  `reports/live_alerts.log`) since no notification credentials were
  supplied — wire up a real provider once you have one.
- Backtests in this environment were run against **synthetic OHLC data**
  in the test suite (this sandbox's egress policy blocks `nseindia.com`
  outright — a 403 policy denial, confirmed via the proxy status endpoint,
  not a code or credentials problem). Before trusting real numbers, run
  the Section 48 acceptance checklist below against live-fetched data.
- **What was verified without live access, and how:** `data/downloader.py`
  and `data/intraday_downloader.py` were checked against the *actual*
  installed `jugaad-data`/`openchart` library source (signatures, real
  column names, real return shapes) and exercised with mocked responses
  shaped exactly like those libraries produce
  (`tests/test_data_source_integration.py`). That process caught and fixed
  three real bugs before they could hit production: a nonexistent
  `NSEData.download()` call, a wrong `exchange=` kwarg (the real API takes
  `segment=`), and code that assumed the timestamp came back as a column
  when OpenChart 0.2.0 actually returns it as the DataFrame's index. It
  also caught a pandas-version-dependent bug in the 4H/1H session
  resampler (`data/intraday_downloader.py`): comparing `Timestamp.value`
  — always nanoseconds — against a `DatetimeIndex.view("int64")` whose
  native unit varies by pandas version (microseconds on pandas 3.x)
  silently collapsed every 1-minute bar into a single bin. Fixed by using
  `DatetimeIndex.searchsorted()` instead of manual int64 arithmetic;
  regression-tested in `tests/test_intraday_downloader.py`.
- **Still unverified without a live fetch:** whether OpenChart's returned
  timestamps are already IST wall-clock or need a UTC→IST conversion (see
  the code comment in `fetch_intraday_1min`) — its own source strips tz
  info after converting from UTC without re-localizing, so this can only
  be confirmed by checking that a real trading day's first bar reads
  ~09:15, not ~03:45 or ~14:45.

## Section 48 acceptance checklist

Run this once real data access is available:

1. `streamlit run app.py` → NIFTY 50 Scanner → run a scan.
2. Selected Stock → pick one, confirm the backtest metrics render and the
   `HISTORICAL BACKTEST RESULT - NOT A GUARANTEE OF FUTURE PERFORMANCE`
   disclaimer is visible.
3. Backtesting page → run 3+ years, verify the Data Sources panel shows
   the actual 4H/1H date range used (or "unavailable").
4. Spot-check a handful of trades manually against a chart.
5. `pytest -k gaps` — verifies gap-up/gap-down/gap-through-SL/gap-through-TP
   and same-candle-entry-rejection behave per Section 41's explicit test
   cases.
6. Charts/Screenshots page → generate and review a setup screenshot.
7. Export Excel/CSV from the Backtesting page.
8. Live Monitor page → scan and confirm gap status + state machine.
9. Confirm `MAX_TRADES_PER_MONTH` / `MAX_TRADES_PER_STOCK_PER_MONTH` are
   respected in the trade log.

## Windows notes (Section 38A)

Console output is ASCII-safe by construction (`utils.safe_print` /
`utils.get_logger` transliterate `Rs.`, `->`, etc. and never crash on a
`UnicodeEncodeError`). Set `PYTHONIOENCODING=utf-8` before running on
Windows as a second line of defense. The Streamlit UI and Excel exports
render full Unicode (Rs. symbol etc.) without restriction — the ASCII-only
rule applies to stdout/stderr, not to the browser or `.xlsx` cells.

## Configuration

Everything in `config.py` is a named constant with a comment pointing back
to the spec section it implements — change thresholds there (or via `.env`
for capital/risk/intraday source) rather than editing strategy code.
