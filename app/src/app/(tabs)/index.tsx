import { useState } from 'react';
import { StyleSheet, View } from 'react-native';

import { CondorCard } from '@/components/CondorCard';
import { Button, Card, Chips, Heading, Muted, Notice, Screen } from '@/components/ui';
import { day, time, todayET } from '@/lib/format';
import { useStore } from '@/lib/store';

type Filter = 'all' | 'daily' | 'weekly';

export default function Signals() {
  const { settings, today, running, message, start } = useStore();
  const [filter, setFilter] = useState<Filter>('all');
  if (!settings) return null;
  if (!settings.passcode) {
    return (
      <Screen title="Signals">
        <Notice tone="warn">Enter your passcode in Settings to connect.</Notice>
      </Screen>
    );
  }

  const stale = !!today && today.data_date !== todayET();
  const condors = today?.condors.filter((c) => filter === 'all' || c.tenor === filter) ?? [];
  const trades = condors.filter((c) => c.signal === 'TRADE').length;
  return (
    <Screen
      title="Signals"
      subtitle={today ? `${day(today.data_date)} · forecast ${time(today.forecast_at)} · priced ${time(today.priced_at)}` : undefined}>
      <View style={styles.row}>
        <Button label="Refresh quotes" onPress={() => start('quotes')} disabled={running || !today || stale} quiet />
        <Button label={running ? 'Running…' : 'Run models'} onPress={() => start('morning')} busy={running} />
      </View>
      {running ? <Muted>GitHub is working. The page updates by itself when it finishes.</Muted> : null}
      {message ? <Notice tone="bad">{message}</Notice> : null}
      {stale ? <Notice tone="warn">{`These signals are from ${day(today.data_date)}. Run the models for today's.`}</Notice> : null}

      {today ? (
        <>
          <Chips<Filter>
            options={[{ value: 'all', label: 'All' }, { value: 'daily', label: 'Daily' }, { value: 'weekly', label: 'Weekly' }]}
            value={filter} onChange={setFilter}
          />
          <Heading>{`${trades} to trade, out of ${condors.length}`}</Heading>
          <Muted>
            {`TRADE passes both rules: reward/risk clears break-even, and is at least ${today.rr_floor.toFixed(2)}. ` +
              'Quotes can lag, so compare with your broker and do not go under the lowest credit.'}
          </Muted>
          {condors.map((c) => (
            // Re-priced condors start over at their new best level.
            <CondorCard key={`${c.ticker}${c.tenor}${c.priced_at}`} condor={c} floor={today.rr_floor} />
          ))}
          {Object.keys(today.skipped).length ? (
            <>
              <Heading>No condor built</Heading>
              <Card>
                {Object.entries(today.skipped).map(([ticker, why]) => <Muted key={ticker}>{`${ticker}: ${why}`}</Muted>)}
              </Card>
            </>
          ) : null}
        </>
      ) : null}
    </Screen>
  );
}

const styles = StyleSheet.create({ row: { flexDirection: 'row', gap: 10 } });
