type N = number | null | undefined;
const ok = (v: N): v is number => typeof v === 'number' && Number.isFinite(v);

export const money = (v: N) => (ok(v) ? `${v < 0 ? '−' : ''}$${Math.abs(v).toLocaleString('en-US', { maximumFractionDigits: 0 })}` : '—');
export const gain = (v: N) => (ok(v) && v > 0 ? `+${money(v)}` : money(v));
export const price = (v: N) => (ok(v) ? v.toLocaleString('en-US', { maximumFractionDigits: 2 }) : '—');
export const pct = (v: N, digits = 0) => (ok(v) ? `${(v * 100).toFixed(digits)}%` : '—');
export const ratio = (v: N) => (ok(v) ? v.toFixed(3) : '—');

const zone = { timeZone: 'America/New_York' } as const;
export const time = (iso: string) => `${new Date(iso).toLocaleTimeString('en-US', { ...zone, hour: 'numeric', minute: '2-digit' })} ET`;
export const day = (date: string) =>
  new Date(`${date.slice(0, 10)}T12:00:00Z`).toLocaleDateString('en-US', { ...zone, weekday: 'short', month: 'short', day: 'numeric' });
export const dateET = (when: string | Date) => new Intl.DateTimeFormat('en-CA', zone).format(new Date(when));
export const todayET = () => dateET(new Date());
