import AsyncStorage from '@react-native-async-storage/async-storage';

export type Stage = 'morning' | 'quotes';
export type Signal = 'TRADE' | 'CAUTION' | 'SKIP';
type Num = number | null;

export type Level = {
  coverage: number; signal: Signal; flag: string; clears_floor: boolean;
  legs: { action: 'BUY' | 'SELL'; type: 'PUT' | 'CALL'; strike: number; price: number }[];
  credit: number; mid_credit: number; natural_credit: Num; min_credit: Num; max_loss: number;
  reward_risk: Num; breakeven_rr: Num; expected_value: Num; p_keep_credit: Num;
  range: [number, number]; breakevens: [number, number]; quote_flag: string | null;
};
export type Condor = Level & {
  ticker: string; tenor: 'daily' | 'weekly'; dte: number; expiration: string; spot: number; priced_at: string;
  matches_forecast_expiry: boolean; earnings_date: string | null; exdiv_date: string | null; other_levels: Level[];
};
export type Forecast = {
  ticker: string; horizon: string; target_date: string; dte: number; start_price: number; predicted_price: number;
  predicted_return: number; ci_low: number; ci_high: number;
};
export type Today = {
  data_date: string; forecast_at: string; priced_at: string; rr_floor: number; condors: Condor[];
  skipped: Record<string, string>; weekly_kept: string[]; forecasts: Forecast[]; models: Models;
};

export type Models = {
  trained_at?: string;
  training: Record<string, { status: string; n_rows: number; n_tickers: number; diagnostics?: string }>;
  blend: Record<string, Blend>;
};
/** The check fields are missing from results made before the checks existed. */
export type Blend = {
  status: string; n_obs: number; label?: string; mixed?: boolean; max_spread?: number; forecast_gap?: Num;
  width_gap?: Num; runs?: number; min_ess?: Num; coverage?: Num; last_outcome?: string;
};

export type Stats = {
  name: string; n: number; total?: number; avg?: number; ror?: Num; win?: number; inside?: number; credit?: number;
  risk?: number; worst?: number; max_drawdown?: number;
};
export type View = {
  label: string; strategies: (Stats & { rule: string; curve: [string, number][] })[]; tickers: Stats[]; dte: Stats[];
};
export type Trade = {
  ticker: string; date: string; expiration: string; tenor: string; dte: number; coverage: number;
  strikes: [number, number, number, number]; credit: number; max_loss: number; reward_risk: Num; close: Num;
  pnl: Num; split: boolean;
};
/** Errors are a share of the starting price. "No change" has no direction or range. */
export type Accuracy = { name: string; n: number; error: Num; direction?: Num; inside?: Num; no_change?: Num };
export type HorizonAccuracy = {
  label: string; left_out: number; periods: number; models: Accuracy[]; tickers: Accuracy[];
  forecasts: {
    ticker: string; date: string; outcome_date: string; start: number; predicted: number; actual: number;
    range: [number, number];
  }[];
};
export type Performance = {
  updated: string; rr_floor: number; views: Record<string, View>; trades: Trade[];
  accuracy?: Record<string, HorizonAccuracy>;
};
export type Run = {
  id: number; status: string; conclusion: string | null; display_title: string; event: string;
  run_started_at: string; updated_at: string; html_url: string;
};

export const REPO = 'vladk-III/condor-signals';
const API = `https://api.github.com/repos/${REPO}`;

/** Results are public; the GitHub token is only needed to start runs. */
export type Settings = { token: string };

export async function loadSettings(): Promise<Settings> {
  return { token: (await AsyncStorage.getItem('github-token')) ?? '' };
}
export const saveSettings = (s: Settings) => AsyncStorage.setItem('github-token', s.token);

async function github({ token }: Settings, path: string, init: { method?: string; body?: string; accept?: string } = {}) {
  const res = await fetch(API + path, {
    method: init.method,
    body: init.body,
    cache: 'no-store',
    headers: {
      Accept: init.accept ?? 'application/vnd.github+json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
  });
  if (res.ok) return res;
  if (res.status === 401) throw new Error('GitHub rejected the token. It may have expired; add a new one in Settings.');
  if (res.headers.get('x-ratelimit-remaining') === '0') {
    throw new Error('Too many requests to GitHub. Try again within the hour, or add a token in Settings.');
  }
  if (init.method === 'POST') throw new Error("The token isn't allowed to start runs. It needs Actions: read and write.");
  throw new Error(res.status === 404 ? 'No results yet. Run the models first.' : `GitHub returned an error (${res.status}).`);
}

export async function loadResults<T>(settings: Settings, name: 'today' | 'performance'): Promise<T> {
  const res = await github(settings, `/contents/app/${name}.json?ref=data`, { accept: 'application/vnd.github.raw+json' });
  return res.json();
}

/** The pipeline's latest runs, newest first. */
export async function loadRuns(settings: Settings): Promise<Run[]> {
  return (await (await github(settings, '/actions/workflows/pipeline.yml/runs?per_page=8')).json()).workflow_runs;
}
export const isRunning = (runs: Run[]) => runs.length > 0 && runs[0].status !== 'completed';

export async function startRun(settings: Settings, stage: Stage) {
  if (!settings.token) throw new Error('Add your GitHub token in Settings to start runs from here.');
  if (isRunning(await loadRuns(settings))) return; // already working on it
  await github(settings, '/actions/workflows/pipeline.yml/dispatches', {
    method: 'POST', body: JSON.stringify({ ref: 'main', inputs: { stage } }),
  });
}
