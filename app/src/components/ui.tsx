import type { ReactNode } from 'react';
import { ActivityIndicator, Pressable, RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { useStore } from '@/lib/store';
import { colors } from '@/lib/theme';

export function Screen({ title, subtitle, children }: { title: string; subtitle?: string; children: ReactNode }) {
  const insets = useSafeAreaInsets();
  const { loading, refresh } = useStore();
  return (
    <ScrollView
      style={{ backgroundColor: colors.canvas }}
      contentContainerStyle={[styles.screen, { paddingTop: insets.top + 20 }]}
      refreshControl={<RefreshControl refreshing={loading} onRefresh={refresh} />}>
      <Text style={styles.title} accessibilityRole="header">{title}</Text>
      {subtitle ? <Text style={styles.muted}>{subtitle}</Text> : null}
      {children}
    </ScrollView>
  );
}

export const Card = ({ children }: { children: ReactNode }) => <View style={styles.card}>{children}</View>;
export const Heading = ({ children }: { children: ReactNode }) => (
  <Text style={styles.heading} accessibilityRole="header">{children}</Text>
);
export const Muted = ({ children }: { children: ReactNode }) => <Text style={styles.muted}>{children}</Text>;

const TONES = {
  good: [colors.good, colors.goodBg], warn: [colors.warn, colors.warnBg], bad: [colors.bad, colors.badBg],
} as const;
export type Tone = keyof typeof TONES;

export const Badge = ({ tone, children }: { tone: Tone; children: ReactNode }) => (
  <Text style={[styles.badge, { color: TONES[tone][0], backgroundColor: TONES[tone][1] }]}>{children}</Text>
);
export const Notice = ({ tone, children }: { tone: Tone; children: ReactNode }) => (
  <Text style={[styles.notice, { color: TONES[tone][0], backgroundColor: TONES[tone][1] }]}>{children}</Text>
);

export function Button({ label, onPress, busy, disabled, quiet }: {
  label: string; onPress: () => void; busy?: boolean; disabled?: boolean; quiet?: boolean;
}) {
  const off = busy || disabled;
  return (
    <Pressable
      accessibilityRole="button" accessibilityState={{ disabled: !!off, busy: !!busy }} disabled={off} onPress={onPress}
      style={({ pressed }) => [styles.button, quiet && styles.quiet, (off || pressed) && { opacity: 0.6 }]}>
      {busy ? <ActivityIndicator size="small" color={quiet ? colors.brand : '#fff'} /> : null}
      <Text style={[styles.buttonText, quiet && { color: colors.brand }]}>{label}</Text>
    </Pressable>
  );
}

export function Chips<T extends string>({ options, value, onChange }: {
  options: { value: T; label: string }[]; value: T; onChange: (v: T) => void;
}) {
  return (
    <View style={styles.chips}>
      {options.map((o) => (
        <Pressable
          key={o.value} accessibilityRole="button" accessibilityState={{ selected: o.value === value }}
          onPress={() => onChange(o.value)} style={[styles.chip, o.value === value && styles.chipOn]}>
          <Text style={{ color: o.value === value ? '#fff' : colors.brand, fontWeight: '600' }}>{o.label}</Text>
        </Pressable>
      ))}
    </View>
  );
}

export const Facts = ({ items }: { items: [string, string][] }) => (
  <View style={styles.facts}>
    {items.map(([label, value]) => (
      <View key={label} style={styles.fact}>
        <Text style={styles.factLabel}>{label}</Text>
        <Text style={styles.factValue}>{value}</Text>
      </View>
    ))}
  </View>
);

const styles = StyleSheet.create({
  screen: { paddingHorizontal: 16, paddingBottom: 32, gap: 12, width: '100%', maxWidth: 760, alignSelf: 'center' },
  title: { fontSize: 28, fontWeight: '700', color: colors.ink },
  heading: { fontSize: 17, fontWeight: '700', color: colors.ink, marginTop: 12 },
  muted: { color: colors.muted, fontSize: 14, lineHeight: 20 },
  card: { backgroundColor: colors.surface, borderRadius: 14, borderWidth: 1, borderColor: colors.line, padding: 14, gap: 10 },
  badge: { fontWeight: '700', fontSize: 13, paddingHorizontal: 10, paddingVertical: 4, borderRadius: 8, overflow: 'hidden' },
  notice: { fontSize: 14, lineHeight: 20, padding: 12, borderRadius: 10, overflow: 'hidden' },
  button: {
    flexDirection: 'row', gap: 8, minHeight: 46, paddingHorizontal: 18, borderRadius: 12, alignItems: 'center',
    justifyContent: 'center', backgroundColor: colors.brand, flexGrow: 1,
  },
  quiet: { backgroundColor: 'transparent', borderWidth: 1, borderColor: colors.brand },
  buttonText: { color: '#fff', fontWeight: '700', fontSize: 15 },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  chip: { paddingHorizontal: 14, paddingVertical: 9, borderRadius: 20, borderWidth: 1, borderColor: colors.line, backgroundColor: colors.surface },
  chipOn: { backgroundColor: colors.brand, borderColor: colors.brand },
  facts: { flexDirection: 'row', flexWrap: 'wrap', rowGap: 10 },
  fact: { width: '33.33%', paddingRight: 6 },
  factLabel: { color: colors.muted, fontSize: 12 },
  factValue: { color: colors.ink, fontSize: 15, fontWeight: '600', fontVariant: ['tabular-nums'] },
});
