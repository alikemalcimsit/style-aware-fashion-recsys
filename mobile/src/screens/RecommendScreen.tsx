import { useEffect, useState } from "react";
import {
  ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, useWindowDimensions, View,
} from "react-native";
import { getHistory, getRecommendations } from "../api";
import { ModelPicker } from "../components/ModelPicker";
import { ProductCard } from "../components/ProductCard";
import { SlotStepper } from "../components/SlotStepper";
import { colors, space } from "../theme";
import { Customer, Item, ModelKey, Recommendation } from "../types";

const PADDING = space(5);
const GAP = space(3);
const DEFAULT_SLOTS = 1;

type Props = { customer: Customer; onBack: () => void };

export function RecommendScreen({ customer, onBack }: Props) {
  const { width } = useWindowDimensions();
  const cardWidth = (Math.min(width, 480) - PADDING * 2 - GAP) / 2;
  const [model, setModel] = useState<ModelKey>("best");
  const [slots, setSlots] = useState(DEFAULT_SLOTS);
  const [liked, setLiked] = useState<number[]>([]);
  const [disliked, setDisliked] = useState<number[]>([]);
  const [history, setHistory] = useState<Item[]>([]);
  const [result, setResult] = useState<Recommendation | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getHistory(customer.user).then(setHistory).catch((err: Error) => setError(err.message));
  }, [customer.user]);

  useEffect(() => {
    setError(null);
    getRecommendations({
      user: customer.user, model, coldSlots: model === "lightgcn" ? 0 : slots, liked, disliked,
    })
      .then(setResult)
      .catch((err: Error) => setError(err.message));
  }, [customer.user, model, slots, liked, disliked]);

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <Pressable onPress={onBack}><Text style={styles.back}>‹ Müşteriler</Text></Pressable>
      <Text style={styles.title}>Müşteri {customer.id}</Text>

      <Text style={styles.section}>SON ALDIKLARI</Text>
      <ScrollView horizontal showsHorizontalScrollIndicator={false} style={{ marginHorizontal: -PADDING }}>
        <View style={styles.historyRow}>
          {history.map((item) => (
            <ProductCard key={item.item} item={item} width={110} />
          ))}
        </View>
      </ScrollView>

      <View style={styles.controls}>
        <ModelPicker value={model} onChange={setModel} />
        <SlotStepper value={slots} onChange={setSlots} disabled={model === "lightgcn"} />
      </View>

      {result && (
        <View style={styles.stats}>
          <Stat label="Ertesi hafta aldı" value={result.bought_next_week} />
          <Stat label="Listede isabet" value={result.hits} accent />
          <Stat label="Beğeni / ret" value={`${liked.length}/${disliked.length}`} />
        </View>
      )}

      <Text style={styles.section}>SANA ÖNERİLENLER</Text>
      {error && <Text style={styles.error}>{error}</Text>}
      {!result && !error && <ActivityIndicator color={colors.orange} />}
      <View style={styles.grid}>
        {result?.items.map((item) => (
          <ProductCard
            key={item.item}
            item={item}
            width={cardWidth}
            onLike={() => setLiked((prev) => [...prev, item.item])}
            onDislike={() => setDisliked((prev) => [...prev, item.item])}
          />
        ))}
      </View>
    </ScrollView>
  );
}

function Stat({ label, value, accent }: { label: string; value: number | string; accent?: boolean }) {
  return (
    <View style={styles.stat}>
      <Text style={[styles.statValue, accent && { color: colors.green }]}>{value}</Text>
      <Text style={styles.statLabel}>{label}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  content: { padding: PADDING, paddingTop: space(6), paddingBottom: space(12) },
  back: { color: colors.blue, fontSize: 15, fontWeight: "600" },
  title: { fontSize: 26, fontWeight: "800", color: colors.ink, marginTop: space(2) },
  section: {
    marginTop: space(6), marginBottom: space(3), fontSize: 12, fontWeight: "700",
    letterSpacing: 1.2, color: colors.orange,
  },
  historyRow: { flexDirection: "row", gap: space(2), paddingHorizontal: PADDING },
  controls: { marginTop: space(6), gap: space(4) },
  stats: {
    flexDirection: "row", marginTop: space(5), backgroundColor: colors.ink, borderRadius: 14,
    paddingVertical: space(3),
  },
  stat: { flex: 1, alignItems: "center" },
  statValue: { color: colors.paper, fontSize: 20, fontWeight: "800" },
  statLabel: { color: "#BDB6AC", fontSize: 11, marginTop: 2 },
  grid: { flexDirection: "row", flexWrap: "wrap", gap: GAP },
  error: { color: colors.orange },
});
