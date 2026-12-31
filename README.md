# ETF bot for Groww

A small program that invests in ETFs by fixed rules, once per trading day, through your Groww account.
It starts in **paper mode** (pretend money). Real orders need two switches turned on by you.

> This is a tool, not investment advice. No rule set guarantees profit. Start small and watch it.

## What it does each day

1. Gets daily prices (free, from Yahoo Finance). If there's no price for today (weekend or market holiday), it does nothing.
2. Reads your Groww holdings and the cash available for delivery buys.
3. Applies the rules in `config.yaml`:
   - **Monthly SIP:** on the first run on or after `sip.day_of_month`, it invests `sip.amount`. Money goes to the ETFs furthest below their target weight, so buying alone keeps the mix close to target. Leftover rupees buy extra units where they fit.
   - **Trend filter:** an equity ETF below its 200-day average gets no SIP money that month. Its share goes to your `safe` ETF, or stays as cash.
   - **Dip top-up:** if an equity ETF falls 5% below its 50-day average while still above the 200-day average, it buys an extra amount (at most 2 times a month, 7 days apart).
   - **Rebalance by selling:** off by default, because selling creates tax.
4. Applies safety limits: largest order, most spent per day, cash to keep untouched, maximum orders per run, and it skips any ETF whose price jumped suspiciously.
5. Places **limit orders** (NSE, delivery/CNC, valid for the day). An order that doesn't fill simply expires at the end of the day.
6. Saves a trade log, and can send the summary to your phone through Telegram.

It only ever trades the ETFs listed in `config.yaml` and the bot's own picks from `universe.yaml`. Your other Groww holdings are never touched.

## Smart trading: charges, take-profit, buying near the low, risk checks

**Every rupee counted.** Each buy and sell is charged exactly as Groww does for ETF delivery trades on NSE
(`etfbot/charges.py`, rates in the `charges:` section): brokerage (lower of ₹20 or 0.1%, minimum ₹5),
STT (0.001% on equity-ETF sales only), stamp duty (0.015% on buys), exchange, SEBI and IPFT fees,
the DP charge on each sale (₹16.5 + ₹3.5) and 18% GST. Profit is always shown after these and after the
estimated tax on the gain (equity ETFs: 20% within 12 months, 12.5% after that above ₹1.25 lakh a year;
gold, international and liquid ETFs: your slab rate `tax.slab_rate_pct`, 12.5% long term for gold and
international; plus 4% cess). Tiny buys whose charges would exceed `trading.max_buy_charge_pct` are skipped.

**Take profit.** When selling a holding would leave at least `trading.take_profit_pct` (default 5%) profit
after all charges and tax, the bot sells it. The safe (liquid) ETF is never sold for profit. The money waits
to buy the same ETF back after a `rebuy_dip_pct` fall; after `rebuy_max_days` it joins the next SIP.
With `take_profit_auto: true` the bot instead uses whichever target, or plain holding, did best over the
last 10 years in its own test (below).

**Market watch.** On GitHub the bot now runs from 09:20 to 15:20 IST every weekday (`python -m etfbot watch`).
It decides the day's orders at the open, then checks prices every minute:
- buys after the price bounces `rebound_pct` off the lowest price seen today (near the day's low), or at
  `buy_deadline` if no bounce comes;
- sells a take-profit holding after its price slips `pullback_pct` from the highest price since the target
  was reached (near the day's high), or at the close if still above the target.
The bounce and slip are learned weekly from the last ~60 days of 5-minute prices and checked on the most
recent days, against buying at 10:30. Nobody can know the day's exact low or high in advance; this gets close
on average.

**Risk checks, every minute.** For each ETF: falling more than its usual daily move (twice = high risk:
no buying today, the buy moves to the next day; once = wait for a bigger bounce), sharp Nifty fall,
India VIX jump, Risk-off market, news brake, downtrend, overbought (RSI above 75). With raised risk, a
profitable holding is sold sooner to protect the profit. `stop_loss_pct` (off by default) can sell losers.

**Limits.** `risk.max_weekly_spend` (default ₹15,000) caps everything bought in a week, on top of the
daily and per-order limits.

**Tested, not assumed.** `python -m etfbot train` (also weekly/monthly on its own) writes `state/timing.json`:
the timing rules' results on unseen days, and a 10-year and 2-year test of a monthly SIP with and without the
take-profit rule, both valued after every charge and tax. The dashboard's "Smart trading" panel shows them.

## Bot picks: choosing ETFs from history, trends and news

On top of the fixed SIP, the bot can choose ETFs by itself. It is on by default and uses 30% of each SIP (`picker.satellite_pct`). The other 70% follows your core ETFs as above.

1. **The list.** `universe.yaml` lists about 30 NSE ETFs: broad market, sectors (banks, IT, pharma, auto, FMCG, metals, PSU), themes, international, gold and silver. ETFs that trade less than ₹1 crore a day are skipped, and so are ETFs with less than a year of history.
2. **History, trend and indicators.** For every ETF it downloads up to 12 years of daily prices and volumes and computes 15 indicators: 12-, 6-, 3- and 1-month returns, distance from the 20- and 200-day averages, the 50/200-day crossover, volatility, fall from the 1-year high, rise from the 1-year low, RSI (14), MACD histogram, Bollinger %B (20), stochastic %K (14) and the volume trend. An ETF below its 200-day average (in a downtrend) is never bought as a pick.
3. **Training.** Once a month it measures how well each indicator's ranking predicted the next month's ranking of returns (information coefficient, with a consistency t-score), builds weightings from the strong ones, and also tests 96 momentum/trend mixes: rank the ETFs each month end, hold the top 3, change a pick only when it drops out of the top 6, and pay about 0.2% per change. It keeps whichever gave the best return for the risk taken. The last 2 years are held back and never used for training, so the dashboard can show how the chosen weights did on data the model never saw, next to a plain Nifty 50.
4. **Market situation.** Every day it checks the Nifty against its 200-day average, the direction of its 50-day average, India VIX against its 1-year median, and how many ETFs are in an uptrend. The result is **Risk-on**, **Neutral** or **Risk-off**. In Risk-off it buys no new picks; that share waits as cash for the next SIP.
5. **News.** It reads the day's market headlines (Google News and Economic Times feeds) and scores each one with a word list (gains, rally, rate cut → positive; crash, selloff, outflows, war → negative). A very negative day (mood at or below `news.brake_score`, −0.35 by default) pulls the **news brake**: no new pick buys and no dip top-ups that day. News is used only as a brake, because headline scores can't be tested reliably on past data.
6. **Safety rule.** After each training the bot compares the picks with the Nifty 50 on the last 2 years, which the model never trained on. If the picks did worse, they are paused: the whole SIP goes to your core ETFs, no new picks are bought, and picks already held are still reviewed monthly. The rule lifts by itself when a later training beats the Nifty 50. Switch it off with `picker.safety_rule: false` (not recommended).
7. **Monthly review.** On SIP day the picks are reviewed: a pick that fell out of the top 6 or into a downtrend is sold, and the picks share of the SIP buys the current top 3.

Change any of this in the dashboard's Settings or in the `picker:` and `news:` sections of `config.yaml`. Set `picker.enabled: false` to go back to the fixed SIP only.

> Past results don't guarantee future returns. The backtest shows how the rules would have done, not what they will do. Selling a pick held under a year is short-term capital gain and is taxed.

## Files

| File | What it is |
|---|---|
| `config.example.yaml` | Settings template. Copy it to `config.yaml` |
| `.env.example` | Secret keys template. Copy it to `.env` (never share this file) |
| `universe.yaml` | The ETFs the bot may pick from |
| `etfbot/` | The program |
| `state/` | Created on first run: `state_paper.json`, `trades_paper.csv`, `runs.log` (and `_live` versions), `model.json` (the trained weights) and `picker_snapshot.json` (today's ranking, market situation and headlines) |
| `tests/` | Automatic tests with made-up prices |

## Step 1: Install (laptop or server)

Needs Python 3.10 or newer.

```bash
cd etf-bot
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp config.example.yaml config.yaml # Windows: copy config.example.yaml config.yaml
```

Open `config.yaml` and set your ETFs, target weights (must add up to 1.0), SIP amount and limits.
The ETFs in the example are placeholders, not recommendations.

## Step 2: Paper mode (no Groww keys needed)

```bash
python -m etfbot run --dry-run    # shows what it would do; saves nothing
python -m etfbot run              # pretend trade, saved to state/trades_paper.csv
python -m etfbot status           # pretend portfolio, weights and gain
```

Run it every trading day for a few weeks (see Step 6 for scheduling) and check that the trades make sense.

## Paper mode on GitHub (free, nothing to install)

The file `.github/workflows/paper.yml` runs the bot in paper mode every weekday at 10:30 IST on GitHub's
machines and saves `state/` back into the repository.

- **See results:** open the repository → **Actions** → the latest "ETF bot (paper)" run. The summary shows
  today's pretend trades and the paper portfolio. The full history is in `state/trades_paper.csv`.
- **Run it now:** Actions → "ETF bot (paper)" → **Run workflow**.
- **Change settings:** edit `config.yaml` on GitHub (pencil icon) and commit.
- **Telegram alerts (optional):** Settings → Secrets and variables → Actions → add `TELEGRAM_BOT_TOKEN` and
  `TELEGRAM_CHAT_ID`, and set `alerts: telegram: true` in `config.yaml`.
- **Cost:** a run takes about 1-2 minutes; GitHub Free includes 2,000 minutes a month for private repositories.
- **Real orders never run on GitHub.** Groww keys must not be stored here, and GitHub's machines have no fixed IP.
  For live trading, use your own server (Steps 3-6).

## The dashboard

`docs/index.html` is a dashboard page, published free with GitHub Pages at
`https://<your-github-name>.github.io/etf-bot/`. After each run the bot writes `docs/data/dashboard.json`,
and the page shows:

- status (running or paused), next check, next SIP, and a run tape of recent and upcoming trading days
- **ETFs the bot invests in**: each ETF by NSE symbol and full fund name, the index it tracks, how many rupees of each SIP it gets, what you hold, and its status this month (gets its share, paused by the trend filter, kept or due to be sold as a pick), plus the next picks it will buy
- a holdings report laid out like Groww's: current value, invested, total returns and 1-day returns, then each ETF with units, average price, market price, 1-day change, returns and current value (sortable). Units bought today count their 1-day return from the buy price.
- a portfolio value chart, holdings vs target weights, and an ETF watch list (returns, 50/200-day averages, trend, dip trigger)
- plain-language analysis, today's plan or the last run, trades and run history
- the market situation (Risk-on, Neutral or Risk-off) with the reasons and today's scored headlines
- the bot's ETF ranking: every ETF in `universe.yaml` with its score, returns and trend, and which ones it holds as picks
- how the ranking model performs: the learned weights, yearly return, worst fall and Sharpe for the training years and the unseen last 2 years, against the Nifty 50, with a growth chart

**Buttons:** Run today's check, Preview today's plan (shows what it would buy, trades nothing), Pause/Resume,
Settings (SIP, ETFs and weights, rules, bot picks, news brake, limits), Refresh and Download trades.

The buttons need a GitHub fine-grained access key (Connect GitHub on the page explains the steps:
only this repository, with Actions and Contents set to Read and write). The key is stored only in your browser.
Without it, the page still shows everything, and the buttons point you to the matching GitHub page.

To switch the page on: repository **Settings → Pages → Build and deployment: Deploy from a branch → main, /docs → Save**.

## Step 3: Groww API access (you do this; never share the keys)

1. On the **Groww API website** (not the app), choose the **Free Trial** plan (₹0). The bot works with it, because prices come from Yahoo.
2. In **Groww Cloud → API Keys**, create a key for the **TOTP** login method. You'll get an API key and a TOTP secret.
3. Copy `.env.example` to `.env` and paste both values there. On Linux/Mac, lock it down: `chmod 600 .env`.

## Step 4: Static IP (required by SEBI for API orders)

Groww accepts API orders only from IP addresses you've registered.

- **Cloud server (recommended):** a small Linux server in the Mumbai region from any major cloud provider, with a fixed (static/elastic) IP. It runs 24x7, so the bot never misses a day.
- **Your laptop:** only with a broadband plan that gives a static IP, and the laptop must be on and awake at run time.

Then in **Groww Cloud → API Keys → Add static IP**, enter the primary IP (and a backup if you have one).
A phone can't be used for this: its IP changes and Android stops background apps.

Check the connection (read-only, places nothing):

```bash
python -m etfbot check-login
```

## Step 5: One test order

Place one small real order to confirm ETF orders work through the API (limited to ₹5,000, asks you to type YES):

```bash
python -m etfbot test-order NIFTYBEES 1 270.50
```

Use a price close to the current market price. Check the order in your Groww app.

## Step 6: Go live and schedule it

1. In `config.yaml`, set `live_trading_enabled: true`. Start with a small `sip.amount`.
2. Schedule a run every weekday at about 10:30 IST. Live orders are only sent between 09:20 and 15:00 IST.

**Linux server (cron):** run `crontab -e` and add (change the path):

```
CRON_TZ=Asia/Kolkata
30 10 * * 1-5 cd /home/ubuntu/etf-bot && .venv/bin/python -m etfbot run --live >> state/cron.log 2>&1
```

**Windows laptop (Task Scheduler):** create a daily task, weekdays at 10:30, that runs
`C:\path\to\etf-bot\.venv\Scripts\python.exe -m etfbot run --live` with "Start in" set to `C:\path\to\etf-bot`.

Running it twice on the same day does nothing (use `--force` only if you really mean it).

## Your phone

- **Telegram alerts:** create a bot with @BotFather, put `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`, set `alerts: telegram: true`. You'll get each day's summary.
- **Emergency stop:** create an empty file named `STOP` in the bot folder (for example from an SSH app on your phone). The bot places nothing while it exists. Delete it to resume.
- **Your holdings:** check them in the Groww app as usual.

## Good to know

- Yahoo prices are free but unofficial and can be delayed by about 15 minutes. If they're missing, the bot skips the day. Limit prices are set 0.3% above the last price, so a buy only fills near that price.
- If an order fails (for example the IP isn't registered), the SIP is tried again on the next run.
- Groww doesn't publish the full list of order status names. The bot logs whatever Groww returns, and the next run records the order's updated status in `trades_live.csv`.
- Not included yet: a check of ETF price against its iNAV (fair value), and backtesting on past prices.
- Tax: buying and holding creates no tax. Selling within 12 months is short-term capital gain. Ask a CA about your situation.

## Tests

```bash
python -m unittest discover -s tests -v
```
