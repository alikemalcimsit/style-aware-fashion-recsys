import { Pressable, StyleSheet, Text, View } from "react-native";
import { colors, space } from "../theme";
import { ModelKey } from "../types";

const OPTIONS: { key: ModelKey; label: string }[] = [
  { key: "best", label: "En iyi" },
  { key: "hybrid", label: "LightGCN+" },
  { key: "lightgcn", label: "LightGCN" },
];

type Props = { value: ModelKey; onChange: (key: ModelKey) => void };

export function ModelPicker({ value, onChange }: Props) {
  return (
    <View style={styles.group}>
      {OPTIONS.map((option) => {
        const active = option.key === value;
        return (
          <Pressable
            key={option.key}
            onPress={() => onChange(option.key)}
            style={[styles.option, active && styles.active]}
          >
            <Text style={[styles.label, active && styles.activeLabel]}>{option.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  group: { flexDirection: "row", backgroundColor: "#ECE5DA", borderRadius: 12, padding: 3 },
  option: { flex: 1, alignItems: "center", paddingVertical: space(2), borderRadius: 10 },
  active: { backgroundColor: colors.ink },
  label: { color: colors.ink, fontWeight: "600", fontSize: 13 },
  activeLabel: { color: colors.paper },
});
