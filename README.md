# Condor Signals

Collects option data at 10:00am ET, trains the models, blends them (BPS: 2,000
particles, both discounts 0.9, no burn-in), prices iron condors on live Yahoo
chains and shows what to trade in a web page and an Android app. You still place
the orders yourself.

This repo is public, so the signals and history are too.

| Part | What it does |
| --- | --- |
| `.github/workflows/pipeline.yml` | Runs the collector if needed, then `engine/run.py` |
| `engine/predictor.py` | The Colab notebook's own code. Regenerate with `build_predictor.py`, don't edit |
| `engine/run.py` | Replaces the notebook's buttons; writes the logs and the app's files |
| `app/` | Expo app (web and Android). Reads the results from GitHub |
| `data` branch | Logs that used to be on Google Drive, plus the app's JSON. The first run creates it from `seed/` |

**TRADE** means both rules pass: the notebook's ✓ flag, and Reward/Risk ≥ 0.11.

**Differences from the notebook** (all in `engine/run.py`):

- BPS training leaves out forecasts beyond 10 expected moves.
- A week's first saved forecast is kept, and weekly BPS training leaves out
  forecasts saved on or after the day of the outcome.
- BPS counts a stretch with no forecasts as one day of forgetting, not one per
  trading day.
- ETHA's week of 2026-10-05 is left out of training and accuracy: a 1-for-3
  reverse split made it look like a 173% gain.
- Each blend pools 16 BPS runs with different random seeds.

## Setup (once)

1. **Website.** Settings > Pages > Source: *GitHub Actions*. Then Actions >
   Website > Run workflow. It appears at https://vladk-iii.github.io/condor-signals/
2. **GitHub token.** github.com > Settings > Developer settings > Fine-grained
   tokens. Give it only this repo and `Options`, with *Actions: read and write*.
   Note its expiry date: automatic runs stop when it expires.
3. **Repo secret.** Settings > Secrets and variables > Actions > new secret
   `COLLECTOR_TOKEN` = that token. It lets a run start the collector.
4. **App.** Paste the token into the app's Settings to use its run buttons.
5. **10:00am timer.** GitHub's own schedule runs hours late, so use a free
   https://cron-job.org account with one job:
   - URL: `https://api.github.com/repos/vladk-III/condor-signals/actions/workflows/pipeline.yml/dispatches`
   - Schedule: 10:00, Monday to Friday, time zone *America/New_York*
   - Method: `POST`, body: `{"ref":"main","inputs":{"stage":"morning"}}`
   - Headers: `Authorization: Bearer <token>` and `Accept: application/vnd.github+json`

   Without it, press *Run models* in the app at 10:00.

**Android:** Actions > Android app > Run workflow builds a new version.

## Checks

    python -m pytest -q tests
    cd app && npx tsc --noEmit && npx expo lint
