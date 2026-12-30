import { Linking, Pressable, StyleSheet, Text, View } from 'react-native';

import { Badge, Card, Facts, Heading, Muted, Notice, Screen, type Tone } from '@/components/ui';
import type { Blend, Run } from '@/lib/api';
import { dateET, day, pct, time, todayET } from '@/lib/format';
import { useStore } from '@/lib/store';
import { colors } from '@/lib/theme';

function Check({ tone, badge, title, detail }: { tone: Tone; badge: string; title: string; detail: string }) {
  return (
    <View style={styles.check}>
      <View style={{ flex: 1 }}>
        <Text style={styles.title}>{title}</Text>
        <Muted>{detail}</Muted>
      </View>
      <Badge tone={tone}>{badge}</Badge>
    </View>
  );
}

const STAGES: Record<string, string> = { morning: 'Run models', quotes: 'Refresh quotes', close: 'Settle trades' };

function runResult(run: Run): [Tone, string] {
  if (run.status !== 'completed') return ['warn', run.status === 'in_progress' ? 'RUNNING' : 'WAITING'];
  return run.conclusion === 'success' ? ['good', 'DONE'] : ['bad', 'FAILED'];
}

function RunRow({ run }: { run: Run }) {
  const [tone, badge] = runResult(run);
  const minutes = Math.round((Date.parse(run.updated_at) - Date.parse(run.run_started_at)) / 60_000);
  return (
    <Pressable accessibilityRole="link" onPress={() => Linking.openURL(run.html_url)}>
      <Check
        tone={tone} badge={badge}
        title={(STAGES[run.display_title] ?? run.display_title) + (run.event === 'schedule' ? ' (backup timer)' : '')}
        detail={`${day(dateET(run.run_started_at))}, ${time(run.run_started_at)}${run.status === 'completed' ? ` · ${Math.max(minutes, 1)} min` : ''}`}
      />
    </Pressable>
  );
}

function BlendCard({ name, blend }: { name: string; blend: Blend }) {
  const checked = blend.mixed !== undefined;
  return (
    <Card>
      <Check
        tone={blend.mixed ? 'good' : 'warn'}
        badge={blend.status !== 'trained' ? 'NOT TRAINED' : !checked ? 'NOT CHECKED' : blend.mixed ? 'MIXED' : 'NOT SETTLED'}
        title={blend.label ?? name.replaceAll('_', ' ')}
        detail={`Learned from ${blend.n_obs} graded forecasts${blend.last_outcome ? `, the latest from ${day(blend.last_outcome)}` : ''}`}
      />
      {checked ? (
        <Facts
          items={[
            ['Forecast shift', pct(blend.forecast_gap)], ['Range shift', pct(blend.width_gap)],
            ['Pass mark', `≤ ${pct(blend.max_spread)}`], ['Inside 90% range', pct(blend.coverage)],
            ['Lowest ESS', pct(blend.min_ess)], ['Runs compared', String(blend.runs)],
          ]}
        />
      ) : null}
    </Card>
  );
}

export default function Diagnostics() {
  const { today, runs, running, message } = useStore();
  const isToday = today?.data_date === todayET();
  const trainedAt = today && (today.models.trained_at ?? today.forecast_at);
  const trainedToday = !!trainedAt && dateET(trainedAt) === todayET();
  const blends = Object.entries(today?.models.blend ?? {});
  return (
    <Screen title="Diagnostics">
      {message ? <Notice tone="bad">{message}</Notice> : null}
      <Card>
        <Check
          title="Today's run" tone={isToday ? 'good' : running ? 'warn' : 'bad'}
          badge={isToday ? 'DONE' : running ? 'RUNNING' : 'NOT YET'}
          detail={today ? `Latest data: ${day(today.data_date)}. Priced ${time(today.priced_at)}.` : 'No results yet.'}
        />
        <Check
          title="Models retrained" tone={trainedToday ? 'good' : 'bad'} badge={trainedToday ? 'TODAY' : 'NOT TODAY'}
          detail={trainedAt ? `${day(dateET(trainedAt))}, ${time(trainedAt)}` : 'Never'}
        />
      </Card>

      <Heading>Hierarchical model sampling</Heading>
      <Card>
        {Object.entries(today?.models.training ?? {}).map(([name, m]) => {
          const ok = m.diagnostics?.startsWith('OK');
          return (
            <Check
              key={name} title={name === 'daily' ? 'Daily tickers' : 'Weekly tickers'} tone={ok ? 'good' : 'warn'}
              badge={m.status !== 'trained' ? 'NOT TRAINED' : ok ? 'MIXED' : 'CHECK'}
              detail={`${m.n_rows} rows, ${m.n_tickers} tickers. ${m.diagnostics?.replace(/^\w+ -- /, '') ?? m.status}`}
            />
          );
        })}
        <Muted>Mixed means R-hat is at most 1.01 and ESS at least 400, with no divergences. R-hat up to about 1.05 is a mild warning.</Muted>
      </Card>

      <Heading>BPS blend</Heading>
      <Muted>
        BPS has no chains, so it is repeated with different random seeds. Shift is the most any ticker&apos;s forecast or
        range moved between repeats, as a share of the forecast&apos;s standard deviation. A large shift means part of the
        forecast is luck of the draw.
      </Muted>
      {blends.map(([name, blend]) => <BlendCard key={name} name={name} blend={blend} />)}

      <Heading>Recent runs</Heading>
      <Card>
        {runs.length ? runs.map((run) => <RunRow key={run.id} run={run} />) : <Muted>None yet.</Muted>}
      </Card>
    </Screen>
  );
}

const styles = StyleSheet.create({
  check: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  title: { color: colors.ink, fontWeight: '600', fontSize: 15 },
});
