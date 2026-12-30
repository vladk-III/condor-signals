# Condor Signals

Collects option data at 10:00am ET, trains the models, blends them (BPS: 2,000
particles, both discounts 0.9, no burn-in), prices iron condors on live Yahoo
chains and shows what to trade in a web page and an Android app. You still place
the orders yourself.

This repo is public, so the signals and history on the `data` branch are too. The
app's passcode protects the buttons that start runs.

| Part | What it does |
| --- | --- |
| `worker/` | Cloudflare Worker: the 10:00am / 4:20pm ET timer, the app's API, the website |
| `.github/workflows/pipeline.yml` | Runs the collector if needed, then `engine/run.py` |
| `engine/predictor.py` | The Colab notebook's own code. Regenerate with `build_predictor.py`, don't edit |
| `engine/run.py` | Replaces the notebook's buttons; writes the logs and the app's files |
| `app/` | Expo app (web and Android) |
| `data` branch | Logs that used to be on Google Drive, plus the app's JSON. The first run creates it from `seed/` |

**TRADE** means both rules pass: the notebook's ✓ flag, and Reward/Risk ≥ 0.11.

## Setup (once)

1. **GitHub token.** github.com > Settings > Developer settings > Fine-grained
   tokens. Give it only this repo and `Options`, with *Contents: read* and
   *Actions: read and write*. Note its expiry date: everything stops when it expires.
2. **This repo's secret.** Settings > Secrets and variables > Actions > new secret
   `COLLECTOR_TOKEN` = that token.
3. **Cloudflare** (free). Workers & Pages > Create > import this repo.
   - Name: `condor-signals`
   - Build command: `cd app && npm ci && npm run build:web`
   - Deploy command: `npx wrangler deploy`
   - Turn off builds for non-production branches, so the `data` branch isn't built
4. **Worker secrets.** In the worker's Settings > Variables and Secrets add, as
   secrets: `GITHUB_TOKEN` (the same token), `GITHUB_REPO` (`owner/name` of this
   repo) and `APP_PASSCODE` (a long passcode you make up).
5. **Test.** Open the worker's address, enter the passcode in Settings, press *Run models*.
6. **Android.** Repo Settings > Secrets and variables > Actions > *Variables*: add
   `APP_URL` = the worker's address. Then Actions > Android app > Run workflow. When
   it finishes, the website's *Download APK* button works.

## Checks

    python -m pytest -q tests
    node --test worker/index.test.mjs
    cd app && npx tsc --noEmit && npx expo lint
