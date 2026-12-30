import { StyleSheet, Text, View } from 'react-native';

import { Card, Muted, Screen } from '@/components/ui';
import { day, pct, price } from '@/lib/format';
import { useStore } from '@/lib/store';
import { colors } from '@/lib/theme';

export default function Forecasts() {
  const { today } = useStore();
  const rows = [...(today?.forecasts ?? [])].sort((a, b) => a.dte - b.dte || a.ticker.localeCompare(b.ticker));
  return (
    <Screen title="Forecasts" subtitle="The blended (BPS) forecast for each ticker, with its 90% range before condor scaling.">
      {rows.length ? (
        <Card>
          {rows.map((f) => (
            <View key={f.ticker} style={styles.row}>
              <View style={{ flex: 1 }}>
                <Text style={styles.ticker}>{f.ticker}</Text>
                <Muted>{`by ${day(f.target_date)}`}</Muted>
              </View>
              <View style={{ alignItems: 'flex-end' }}>
                <Text style={styles.value}>
                  {`$${price(f.start_price)} → $${price(f.predicted_price)}  (${f.predicted_return >= 0 ? '+' : ''}${pct(f.predicted_return, 2)})`}
                </Text>
                <Muted>{`$${price(f.ci_low)} – $${price(f.ci_high)}`}</Muted>
              </View>
            </View>
          ))}
        </Card>
      ) : <Muted>No forecasts yet.</Muted>}
    </Screen>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', alignItems: 'center', paddingBottom: 10, borderBottomWidth: 1, borderColor: colors.line },
  ticker: { fontSize: 16, fontWeight: '700', color: colors.ink },
  value: { color: colors.ink, fontWeight: '600', fontVariant: ['tabular-nums'] },
});
