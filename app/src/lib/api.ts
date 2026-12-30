import AsyncStorage from '@react-native-async-storage/async-storage';
import { Platform } from 'react-native';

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
  skipped: Record<string, string>; weekly_kept: string[]; forecasts: Forecast[];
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
export type Performance = { updated: string; rr_floor: number; views: Record<string, View>; trades: Trade[] };
export type Run = { status: string; conclusion: string | null; started_at: string } | null;

// The website is served by the API itself; the Android app needs the address.
const DEFAULT_URL = Platform.OS === 'web' ? '' : (process.env.EXPO_PUBLIC_API_URL ?? '');

export type Settings = { url: string; passcode: string };

export async function loadSettings(): Promise<Settings> {
  const saved = await AsyncStorage.getItem('settings');
  return { url: DEFAULT_URL, passcode: '', ...(saved ? JSON.parse(saved) : {}) };
}
export const saveSettings = (s: Settings) => AsyncStorage.setItem('settings', JSON.stringify(s));

export async function call<T>(settings: Settings, path: string, body?: object): Promise<T> {
  const res = await fetch(settings.url.trim().replace(/\/+$/, '') + path, {
    method: body ? 'POST' : 'GET',
    headers: { Authorization: `Bearer ${settings.passcode}` },
    body: body && JSON.stringify(body),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) throw new Error(data?.error ?? `The server did not answer properly (${res.status}).`);
  return data;
}
