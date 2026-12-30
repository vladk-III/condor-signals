import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';

import {
  isRunning, loadResults, loadRuns, loadSettings, saveSettings, startRun,
  type Performance, type Run, type Settings, type Stage, type Today,
} from './api';

type Store = {
  settings: Settings | null; today: Today | null; performance: Performance | null; runs: Run[];
  running: boolean; loading: boolean; message: string | null;
  updateSettings: (s: Settings) => Promise<void>; refresh: () => Promise<void>; start: (stage: Stage) => Promise<void>;
};
const Context = createContext<Store | null>(null);
const POLL_MS = 20_000;
const text = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function StoreProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [today, setToday] = useState<Today | null>(null);
  const [performance, setPerformance] = useState<Performance | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    loadSettings().then(setSettings);
  }, []);

  const refresh = useCallback(async () => {
    if (!settings) return;
    setLoading(true);
    setMessage(null);
    const [t, p, s] = await Promise.allSettled([
      loadResults<Today>(settings, 'today'),
      loadResults<Performance>(settings, 'performance'),
      loadRuns(settings),
    ]);
    if (t.status === 'fulfilled') setToday(t.value);
    else setMessage(text(t.reason));
    if (p.status === 'fulfilled') setPerformance(p.value);
    if (s.status === 'fulfilled') {
      setRuns(s.value);
      setRunning(isRunning(s.value));
    }
    setLoading(false);
  }, [settings]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- loading from the server is the effect
    refresh();
  }, [refresh]);

  // While GitHub works, check back until it is done, then load the results.
  useEffect(() => {
    if (!running || !settings) return;
    const timer = setInterval(async () => {
      try {
        const latest = await loadRuns(settings);
        setRuns(latest);
        if (isRunning(latest)) return;
        setRunning(false);
        await refresh();
        if (latest[0]?.conclusion !== 'success') {
          setMessage('The last run failed, so these are the previous results. The GitHub Actions log says why.');
        }
      } catch {
        // A dropped connection: try again on the next tick.
      }
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [running, settings, refresh]);

  const start = useCallback(async (stage: Stage) => {
    if (!settings) return;
    setMessage(null);
    try {
      await startRun(settings, stage);
      // GitHub takes a few seconds to list a new run; polling starts after that.
      setRunning(true);
    } catch (e) {
      setMessage(text(e));
    }
  }, [settings]);

  const updateSettings = useCallback(async (s: Settings) => {
    await saveSettings(s);
    setSettings(s);
  }, []);

  const value = useMemo(
    () => ({ settings, today, performance, runs, running, loading, message, updateSettings, refresh, start }),
    [settings, today, performance, runs, running, loading, message, updateSettings, refresh, start]
  );
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function useStore() {
  const store = useContext(Context);
  if (!store) throw new Error('useStore needs a StoreProvider');
  return store;
}
