import { useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import type { Accuracy, HorizonAccuracy } from '@/lib/api';
import { day, pct, price } from '@/lib/format';
import { colors } from '@/lib/theme';

import { Card, Chips, Facts, Heading, Muted } from './ui';

type Forecast = HorizonAccuracy['forecasts'][number];

function TickerRow({ t }: { t: Accuracy }) {
  const better = (t.error ?? 0) < (t.no_change ?? 0);
  return (
    <View style={styles.row}>
      <View style={{ flex: 1 }}>
        <Text style={styles.name}>{t.name}</Text>
        <Muted>{`${t.n} graded · ${pct(t.direction)} right direction · ${pct(t.inside)} in range`}</Muted>
      </View>
      <View style={styles.end}>
        <Text style={[styles.value, { color: better ? colors.good : colors.bad }]}>{pct(t.error, 2)}</Text>
        <Muted>{`vs ${pct(t.no_change, 2)}`}</Muted>
      </View>
    </View>
  );
}

function ForecastRow({ f }: { f: Forecast }) {
  const miss = (f.predicted - f.actual) / f.start;
  const inside = f.actual >= f.range[0] && f.actual <= f.range[1];
  return (
    <View style={styles.row}>
      <View style={{ flex: 1 }}>
        <Text style={styles.name}>{`${f.ticker} · ${day(f.date)} → ${day(f.outcome_date)}`}</Text>
        <Muted>{`From $${price(f.start)}: forecast $${price(f.predicted)}, actual $${price(f.actual)}`}</Muted>
      </View>
      <View style={styles.end}>
        <Text style={styles.value}>{`${miss >= 0 ? '+' : ''}${pct(miss, 2)}`}</Text>
        <Text style={{ color: inside ? colors.good : colors.bad }}>{inside ? 'in range' : 'outside'}</Text>
      </View>
    </View>
  );
}

/** How close the forecast prices came to what happened. */
export function ForecastAccuracy({ accuracy }: { accuracy: Record<string, HorizonAccuracy> }) {
  const horizons = Object.entries(accuracy);
  const [chosen, setChosen] = useState('next_day');
  const [all, setAll] = useState(false);
  const shown = accuracy[chosen] ?? horizons[0]?.[1];
  if (!shown) return <Muted>Nothing graded yet. This fills in after the next run.</Muted>;

  const blend = shown.models[0];
  const still = shown.models[shown.models.length - 1];
  const forecasts = all ? shown.forecasts : shown.forecasts.slice(0, 20);
  return (
    <>
      <Muted>Forecast price against the price collected on the target date, usually mid-morning, not the 4:00pm close.</Muted>
      <Chips
        options={horizons.map(([value, h]) => ({ value, label: h.label }))} value={chosen}
        onChange={(v) => { setChosen(v); setAll(false); }}
      />
      <Heading>Typical miss</Heading>
      <Card>
        {shown.models.map((m) => (
          <View key={m.name} style={styles.row}>
            <Text style={[styles.name, { flex: 1 }]}>{m.name}</Text>
            <Text style={styles.value}>{pct(m.error, 2)}</Text>
          </View>
        ))}
        <Muted>
          {`The average gap between forecast and actual, as a share of the price. "No change" guesses the price stays put, so a forecast only adds something if it beats ${pct(still.error, 2)}.`}
        </Muted>
        <Facts
          items={[
            ['Right direction', pct(blend.direction)], ['Inside 90% range', pct(blend.inside)], ['Forecasts', String(blend.n)],
          ]}
        />
        {shown.left_out ? (
          <Muted>{`${shown.left_out} more were left out: they were saved on or after the day of the outcome, so they are not real forecasts.`}</Muted>
        ) : null}
        {shown.periods < 10 ? <Muted>{`These cover only ${shown.periods} dates, too few to judge.`}</Muted> : null}
      </Card>

      <Heading>Blend by ticker</Heading>
      <Muted>Typical miss against the no-change guess. Green means the blend was closer.</Muted>
      <Card>{shown.tickers.map((t) => <TickerRow key={t.name} t={t} />)}</Card>

      <Heading>Latest graded forecasts</Heading>
      <Card>
        {forecasts.map((f) => <ForecastRow key={f.ticker + f.date} f={f} />)}
        {forecasts.length < shown.forecasts.length ? (
          <Pressable accessibilityRole="button" onPress={() => setAll(true)}>
            <Text style={styles.link}>{`Show ${shown.forecasts.length}`}</Text>
          </Pressable>
        ) : null}
      </Card>
    </>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingVertical: 6 },
  end: { alignItems: 'flex-end' },
  name: { color: colors.ink, fontWeight: '600', fontSize: 15 },
  value: { color: colors.ink, fontWeight: '700', fontVariant: ['tabular-nums'] },
  link: { color: colors.brand, fontWeight: '700', textAlign: 'center', padding: 8 },
});
