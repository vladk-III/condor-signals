import { useState } from 'react';
import { Linking, Platform, StyleSheet, Text, TextInput } from 'react-native';

import { Button, Card, Muted, Notice, Screen } from '@/components/ui';
import { REPO } from '@/lib/api';
import { useStore } from '@/lib/store';
import { colors } from '@/lib/theme';

function TokenForm({ initial }: { initial: string }) {
  const { updateSettings, message, loading } = useStore();
  const [token, setToken] = useState(initial);
  const [saved, setSaved] = useState(false);
  return (
    <Card>
      <Text style={styles.label}>GitHub token</Text>
      <Muted>Only needed for the Run models and Refresh quotes buttons. It is stored on this device and sent only to GitHub.</Muted>
      <TextInput
        style={styles.input} value={token} onChangeText={setToken} secureTextEntry autoCapitalize="none"
        autoCorrect={false} accessibilityLabel="GitHub token"
      />
      <Button label="Save" onPress={() => updateSettings({ token: token.trim() }).then(() => setSaved(true))} />
      {saved && !loading ? <Notice tone={message ? 'bad' : 'good'}>{message ?? 'Saved.'}</Notice> : null}
    </Card>
  );
}

export default function Settings() {
  const { settings } = useStore();
  return (
    <Screen title="Settings">
      {settings ? <TokenForm initial={settings.token} /> : null}
      {Platform.OS === 'web' ? (
        <Card>
          <Text style={styles.label}>Android app</Text>
          <Muted>Open this page on your phone and download it. Android will ask you to allow installing from the browser.</Muted>
          <Button
            label="Download APK" quiet
            onPress={() => Linking.openURL(`https://github.com/${REPO}/releases/latest/download/condor-signals.apk`)}
          />
        </Card>
      ) : null}
    </Screen>
  );
}

const styles = StyleSheet.create({
  label: { color: colors.ink, fontWeight: '600' },
  input: { borderWidth: 1, borderColor: colors.line, borderRadius: 10, padding: 12, fontSize: 16, color: colors.ink },
});
