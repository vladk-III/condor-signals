import { useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Svg, { Line, Polyline } from 'react-native-svg';

import { day, gain } from '@/lib/format';
import { colors } from '@/lib/theme';

const HEIGHT = 140;

/** Cumulative P&L, one point per trading period, starting from $0. */
export function Curve({ points }: { points: [string, number][] }) {
  const [width, setWidth] = useState(0);
  const values = [0, ...points.map(([, v]) => v)];
  const top = Math.max(...values), bottom = Math.min(...values);
  const y = (v: number) => 6 + ((top - v) / (top - bottom || 1)) * (HEIGHT - 12);
  const x = (i: number) => (i / (values.length - 1)) * width;
  const last = values[values.length - 1];
  return (
    <View accessible accessibilityLabel={`Cumulative profit and loss, now ${gain(last)}`}>
      <View style={styles.row}>
        <Text style={styles.label}>{`High ${gain(top)}`}</Text>
        <Text style={styles.label}>{`Low ${gain(bottom)}`}</Text>
      </View>
      <View style={{ height: HEIGHT }} onLayout={(e) => setWidth(e.nativeEvent.layout.width)}>
        {width ? (
          <Svg width={width} height={HEIGHT}>
            <Line x1={0} x2={width} y1={y(0)} y2={y(0)} stroke={colors.muted} strokeDasharray="4 4" />
            <Polyline
              points={values.map((v, i) => `${x(i)},${y(v)}`).join(' ')} fill="none" strokeWidth={2.5}
              strokeLinejoin="round" stroke={last >= 0 ? colors.good : colors.bad}
            />
          </Svg>
        ) : null}
      </View>
      <View style={styles.row}>
        <Text style={styles.label}>{day(points[0][0])}</Text>
        <Text style={styles.label}>{day(points[points.length - 1][0])}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: 'row', justifyContent: 'space-between' },
  label: { color: colors.muted, fontSize: 12 },
});
