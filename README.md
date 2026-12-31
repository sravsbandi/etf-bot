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

It only ever trades the ETFs listed in `config.yaml`. Your other Groww holdings are never touched.

## Files

| File | What it is |
|---|---|
| `config.example.yaml` | Settings template. Copy it to `config.yaml` |
| `.env.example` | Secret keys template. Copy it to `.env` (never share this file) |
| `etfbot/` | The program |
| `state/` | Created on first run: `state_paper.json`, `trades_paper.csv`, `runs.log` (and `_live` versions) |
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
- holdings value, money invested, gain, cash and today's move
- a portfolio value chart, holdings vs target weights, and an ETF watch list (returns, 50/200-day averages, trend, dip trigger)
- plain-language analysis, today's plan or the last run, trades and run history

**Buttons:** Run today's check, Preview today's plan (shows what it would buy, trades nothing), Pause/Resume,
Settings (SIP, ETFs and weights, rules, limits), Refresh and Download trades.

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
