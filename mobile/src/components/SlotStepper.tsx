import { Pressable, StyleSheet, Text, View } from "react-native";
import { colors, space } from "../theme";

const MAX_SLOTS = 4;

type Props = { value: number; onChange: (value: number) => void; disabled?: boolean };

export function SlotStepper({ value, onChange, disabled }: Props) {
  const step = (delta: number) => onChange(Math.min(MAX_SLOTS, Math.max(0, value + delta)));
  return (
    <View style={[styles.row, disabled && { opacity: 0.4 }]}>
      <Text style={styles.label}>Yeni ürünlere ayrılan yer</Text>
      <View style={styles.stepper}>
        <Pressable disabled={disabled} onPress={() => step(-1)} style={styles.button}>
          <Text style={styles.buttonText}>−</Text>
        </Pressable>
        <Text style={styles.value}>{value}</Text>
        <Pressable disabled={disabled} onPress={() => step(1)} style={styles.button}>
          <Text style={styles.buttonText}>+</Text>
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  label: { color: colors.ink, fontSize: 14 },
  stepper: { flexDirection: "row", alignItems: "center", gap: space(3) },
  button: {
    width: 34,
    height: 34,
    borderRadius: 17,
    borderWidth: 1,
    borderColor: colors.line,
    backgroundColor: colors.card,
    alignItems: "center",
    justifyContent: "center",
  },
  buttonText: { fontSize: 18, color: colors.ink },
  value: { fontSize: 18, fontWeight: "700", color: colors.orange, minWidth: 14, textAlign: "center" },
});
