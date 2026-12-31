import { useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { Curve } from '@/components/Curve';
import { ForecastAccuracy } from '@/components/ForecastAccuracy';
import { Card, Chips, Facts, Heading, Muted, Screen } from '@/components/ui';
import type { Performance, Stats, Trade } from '@/lib/api';
import { day, gain, money, pct, price } from '@/lib/format';
import { useStore } from '@/lib/store';
import { colors } from '@/lib/theme';

const pnlColor = (v: number) => (v >= 0 ? colors.good : colors.bad);

function StatRows({ rows }: { rows: Stats[] }) {
  return (
    <Card>
      {rows.map((r) => (
        <View key={r.name} style={styles.row}>
          <Text style={styles.name}>{r.name}</Text>
          <Muted>{`${r.n} · ${pct(r.win)} won · ${pct(r.ror, 1)} on risk`}</Muted>
          <Text style={[styles.pnl, { color: pnlColor(r.total ?? 0) }]}>{gain(r.total)}</Text>
        </View>
      ))}
    </Card>
  );
}

function TradeRow({ t }: { t: Trade }) {
  return (
    <View style={styles.row}>
      <View style={{ flex: 1 }}>
        <Text style={styles.name}>{`${t.ticker} · ${pct(t.coverage)} range`}</Text>
        <Muted>{`${t.strikes.map(price).join(' / ')}`}</Muted>
        <Muted>{`${day(t.date)} → ${day(t.expiration)}${t.close === null ? '' : ` · closed $${price(t.close)}`}${t.split ? ' · ⚠ split, check' : ''}`}</Muted>
      </View>
      {t.pnl === null
        ? <Muted>{`Pending · ${money(t.credit)}`}</Muted>
        : <Text style={[styles.pnl, { color: pnlColor(t.pnl) }]}>{gain(t.pnl)}</Text>}
    </View>
  );
}

function Condors({ performance }: { performance: Performance }) {
  const [level, setLevel] = useState('traded');
  const [rule, setRule] = useState('rr_floor');
  const [all, setAll] = useState(false);
  const view = performance.views[level];
  if (!view) return <Muted>No history yet.</Muted>;

  const picked = view.strategies.find((s) => s.rule === rule);
  const trades = all ? performance.trades : performance.trades.slice(0, 20);
  return (
    <>
      <Muted>Per contract, at the estimated fill, held to the 4:00pm close on expiry.</Muted>
      <Chips
        options={Object.entries(performance.views).map(([value, v]) => ({ value, label: v.label }))}
        value={level} onChange={setLevel}
      />
      <Heading>Strategies</Heading>
      <Card>
        {view.strategies.map((s) => (
          <Pressable
            key={s.rule} accessibilityRole="button" accessibilityState={{ selected: s.rule === rule }}
            onPress={() => setRule(s.rule)} style={[styles.row, s.rule === rule && styles.selected]}>
            <Text style={styles.name}>{s.name}</Text>
            <Muted>{s.n ? `${s.n} trades` : 'no trades'}</Muted>
            {s.n ? <Text style={[styles.pnl, { color: pnlColor(s.total ?? 0) }]}>{gain(s.total)}</Text> : null}
          </Pressable>
        ))}
      </Card>
      {picked?.n ? (
        <Card>
          <Text style={styles.name}>{picked.name}</Text>
          <Curve points={picked.curve} />
          <Facts
            items={[
              ['Return on risk', pct(picked.ror, 1)], ['Win rate', pct(picked.win)], ['Avg / trade', gain(picked.avg)],
              ['Avg premium', money(picked.credit)], ['Avg risk', money(picked.risk)],
              ['Max drawdown', money(picked.max_drawdown)], ['Worst trade', gain(picked.worst)],
              ['Inside range', pct(picked.inside)], ['Trades', String(picked.n)],
            ]}
          />
          {picked.n < 30 ? <Muted>{`Only ${picked.n} settled trades so far, too few to judge.`}</Muted> : null}
        </Card>
      ) : <Muted>Nothing has settled for this strategy yet.</Muted>}

      {view.tickers.length ? (
        <>
          <Heading>By ticker</Heading>
          <StatRows rows={view.tickers} />
          <Heading>By days to expiry</Heading>
          <StatRows rows={view.dte} />
        </>
      ) : null}

      <Heading>Trades</Heading>
      <Card>
        {trades.length ? trades.map((t) => <TradeRow key={`${t.ticker}${t.date}${t.tenor}`} t={t} />) : <Muted>None yet.</Muted>}
        {trades.length < performance.trades.length ? (
          <Pressable accessibilityRole="button" onPress={() => setAll(true)}>
            <Text style={styles.link}>{`Show all ${performance.trades.length}`}</Text>
          </Pressable>
        ) : null}
      </Card>
    </>
  );
}

export default function History() {
  const { performance } = useStore();
  const [tab, setTab] = useState<'condors' | 'forecasts'>('condors');
  return (
    <Screen title="History">
      <Chips
        options={[{ value: 'condors', label: 'Condors' }, { value: 'forecasts', label: 'Forecast accuracy' }]}
        value={tab} onChange={setTab}
      />
      {!performance ? <Muted>No history yet.</Muted>
        : tab === 'condors' ? <Condors performance={performance} />
          : <ForecastAccuracy accuracy={performance.accuracy ?? {}} />}
    </Screen>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingVertical: 8, paddingHorizontal: 6, borderRadius: 8 },
  selected: { backgroundColor: colors.canvas },
  name: { flex: 1, color: colors.ink, fontWeight: '600', fontSize: 15 },
  pnl: { minWidth: 70, textAlign: 'right', fontWeight: '700', fontVariant: ['tabular-nums'] },
  link: { color: colors.brand, fontWeight: '700', textAlign: 'center', padding: 8 },
});
