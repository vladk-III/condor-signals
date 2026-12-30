import { useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import type { Condor, Signal } from '@/lib/api';
import { day, gain, money, pct, price, ratio } from '@/lib/format';
import { colors } from '@/lib/theme';

import { Badge, Card, Chips, Facts, Muted, type Tone } from './ui';

const TONE: Record<Signal, Tone> = { TRADE: 'good', CAUTION: 'warn', SKIP: 'bad' };
const levelKey = (coverage: number) => String(Math.round(coverage * 100));

export function CondorCard({ condor, floor }: { condor: Condor; floor: number }) {
  const [open, setOpen] = useState(condor.signal === 'TRADE');
  const [level, setLevel] = useState(levelKey(condor.coverage));
  const levels = [condor, ...condor.other_levels].sort((a, b) => b.coverage - a.coverage);
  const shown = levels.find((l) => levelKey(l.coverage) === level) ?? condor;
  const notes = [
    condor.earnings_date && `Earnings ${day(condor.earnings_date)}, before expiry`,
    condor.exdiv_date && `Ex-dividend ${day(condor.exdiv_date)}: the short call can be assigned early`,
    shown.quote_flag,
    !condor.matches_forecast_expiry && "The forecast's own expiry was not listed; this is the nearest one",
  ].filter((note): note is string => !!note);

  return (
    <Card>
      <Pressable
        accessibilityRole="button" accessibilityState={{ expanded: open }} onPress={() => setOpen(!open)}
        style={styles.head}>
        <View style={{ flex: 1 }}>
          <Text style={styles.ticker}>{condor.ticker}</Text>
          <Muted>{`${condor.dte} DTE · expires ${day(condor.expiration)} · spot $${price(condor.spot)}`}</Muted>
        </View>
        <View style={{ alignItems: 'flex-end', gap: 4 }}>
          <Badge tone={TONE[shown.signal]}>{shown.signal}</Badge>
          <Text style={styles.credit}>{`${money(shown.credit)} credit`}</Text>
          <Text style={styles.credit}>{`${ratio(shown.reward_risk)} reward/risk`}</Text>
        </View>
      </Pressable>
      {notes.map((note) => <Text key={note} style={styles.note}>{`⚠ ${note}`}</Text>)}

      {open ? (
        <>
          <Chips
            options={levels.map((l) => ({
              value: levelKey(l.coverage), label: `${levelKey(l.coverage)}%${l === condor ? ' · best' : ''}`,
            }))}
            value={level} onChange={setLevel}
          />
          <View style={styles.legs}>
            {shown.legs.map((leg) => (
              <View key={leg.action + leg.type} style={styles.leg}>
                <Text style={[styles.action, { color: leg.action === 'SELL' ? colors.bad : colors.good }]}>{leg.action}</Text>
                <Text style={styles.strike}>{`$${price(leg.strike)} ${leg.type.toLowerCase()}`}</Text>
                <Text style={styles.premium}>{`$${leg.price.toFixed(2)}`}</Text>
              </View>
            ))}
          </View>
          <Facts
            items={[
              ['Lowest credit', money(shown.min_credit)],
              ['Est. fill', money(shown.credit)],
              ['Mid', money(shown.mid_credit)],
              ['Max loss', money(shown.max_loss)],
              ['Reward/risk', ratio(shown.reward_risk)],
              ['Break-even', ratio(shown.breakeven_rr)],
              ['Expected value', gain(shown.expected_value)],
              ['Keep full credit', pct(shown.p_keep_credit)],
              ['Range', `${price(shown.range[0])}–${price(shown.range[1])}`],
            ]}
          />
          <Muted>{`${shown.flag} · ${shown.clears_floor ? 'clears' : 'below'} the ${floor.toFixed(2)} reward/risk rule`}</Muted>
        </>
      ) : null}
    </Card>
  );
}

const styles = StyleSheet.create({
  head: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  ticker: { fontSize: 20, fontWeight: '700', color: colors.ink },
  credit: { color: colors.ink, fontWeight: '600' },
  note: { color: colors.warn, fontSize: 14, lineHeight: 20 },
  legs: { borderTopWidth: 1, borderColor: colors.line },
  leg: { flexDirection: 'row', paddingVertical: 8, borderBottomWidth: 1, borderColor: colors.line },
  action: { width: 56, fontWeight: '700' },
  strike: { flex: 1, color: colors.ink, fontSize: 16, fontWeight: '600' },
  premium: { color: colors.muted, fontVariant: ['tabular-nums'] },
});
