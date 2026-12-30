import { useState } from 'react';
import { Linking, Platform, StyleSheet, Text, TextInput } from 'react-native';

import { Button, Card, Muted, Notice, Screen } from '@/components/ui';
import type { Settings as Values } from '@/lib/api';
import { useStore } from '@/lib/store';
import { colors } from '@/lib/theme';

function Form({ initial }: { initial: Values }) {
  const { updateSettings, today, message, loading } = useStore();
  const [url, setUrl] = useState(initial.url);
  const [passcode, setPasscode] = useState(initial.passcode);
  const [saved, setSaved] = useState(false);
  const native = Platform.OS !== 'web';
  return (
    <Card>
      {native ? (
        <>
          <Text style={styles.label}>Website address</Text>
          <TextInput
            style={styles.input} value={url} onChangeText={setUrl} autoCapitalize="none" autoCorrect={false}
            keyboardType="url" accessibilityLabel="Website address" placeholder="https://condor-signals.….workers.dev"
          />
        </>
      ) : null}
      <Text style={styles.label}>Passcode</Text>
      <TextInput
        style={styles.input} value={passcode} onChangeText={setPasscode} secureTextEntry autoCapitalize="none"
        accessibilityLabel="Passcode"
      />
      <Button
        label="Save" disabled={!passcode || (native && !url)}
        onPress={() => updateSettings({ url, passcode }).then(() => setSaved(true))}
      />
      {saved && !loading ? (
        message ? <Notice tone="bad">{message}</Notice> : today ? <Notice tone="good">Connected.</Notice> : null
      ) : null}
    </Card>
  );
}

export default function Settings() {
  const { settings } = useStore();
  return (
    <Screen title="Settings">
      {settings ? <Form initial={settings} /> : null}
      {Platform.OS === 'web' ? (
        <Card>
          <Text style={styles.label}>Android app</Text>
          <Muted>Open this page on your phone and download it. Android will ask you to allow installing from the browser.</Muted>
          <Button label="Download APK" quiet onPress={() => Linking.openURL('/download')} />
        </Card>
      ) : null}
    </Screen>
  );
}

const styles = StyleSheet.create({
  label: { color: colors.ink, fontWeight: '600' },
  input: { borderWidth: 1, borderColor: colors.line, borderRadius: 10, padding: 12, fontSize: 16, color: colors.ink },
});
