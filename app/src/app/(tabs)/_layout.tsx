import Feather from '@expo/vector-icons/Feather';
import { Tabs } from 'expo-router/js-tabs';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { colors } from '@/lib/theme';

const TABS = [
  { name: 'index', title: 'Signals', icon: 'target' },
  { name: 'forecasts', title: 'Forecasts', icon: 'trending-up' },
  { name: 'history', title: 'History', icon: 'bar-chart-2' },
  { name: 'diagnostics', title: 'Diagnostics', icon: 'activity' },
  { name: 'settings', title: 'Settings', icon: 'settings' },
] as const;

export default function TabLayout() {
  const { bottom } = useSafeAreaInsets();
  return (
    <Tabs
      screenOptions={{
        headerShown: false, tabBarActiveTintColor: colors.brand, tabBarInactiveTintColor: colors.muted,
        tabBarStyle: { backgroundColor: colors.surface, borderTopColor: colors.line, height: 58 + bottom },
        tabBarLabelStyle: { lineHeight: 16 },
      }}>
      {TABS.map(({ name, title, icon }) => (
        <Tabs.Screen
          key={name} name={name}
          options={{ title, tabBarIcon: ({ color, size }) => <Feather name={icon} size={size} color={color} /> }}
        />
      ))}
    </Tabs>
  );
}
