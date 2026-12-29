import { useEffect, useState } from "react";
import { ActivityIndicator, FlatList, Pressable, StyleSheet, Switch, Text, View } from "react-native";
import { getCustomers } from "../api";
import { colors, space } from "../theme";
import { Customer } from "../types";

type Props = { onPick: (customer: Customer) => void };

export function CustomerScreen({ onPick }: Props) {
  const [onlyNew, setOnlyNew] = useState(false);
  const [customers, setCustomers] = useState<Customer[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    setError(null);
    getCustomers(onlyNew)
      .then(setCustomers)
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [onlyNew]);

  return (
    <View style={styles.screen}>
      <Text style={styles.kicker}>H&M · 105.542 ÜRÜN</Text>
      <Text style={styles.title}>Tarza duyarlı{"\n"}moda önerisi</Text>
      <Text style={styles.lead}>
        Bir müşteri seç; geçmiş alışverişlerine göre ertesi hafta için 12 ürün önerelim.
      </Text>
      <View style={styles.filter}>
        <Text style={styles.filterText}>Sadece ertesi hafta yeni ürün alanlar</Text>
        <Switch value={onlyNew} onValueChange={setOnlyNew} trackColor={{ true: colors.orange }} />
      </View>
      {loading && <ActivityIndicator color={colors.orange} style={{ marginTop: space(8) }} />}
      {error && <Text style={styles.error}>{error}</Text>}
      {!loading && !error && (
        <FlatList
          data={customers}
          keyExtractor={(c) => String(c.user)}
          contentContainerStyle={{ paddingBottom: space(10) }}
          renderItem={({ item }) => (
            <Pressable onPress={() => onPick(item)} style={styles.row}>
              <View style={styles.avatar}>
                <Text style={styles.avatarText}>{item.id.slice(-2).toUpperCase()}</Text>
              </View>
              <View style={{ flex: 1 }}>
                <Text style={styles.rowTitle}>Müşteri {item.id}</Text>
                <Text style={styles.rowSub}>{item.purchases} ürün satın almış</Text>
              </View>
              <Text style={styles.chevron}>›</Text>
            </Pressable>
          )}
        />
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, paddingHorizontal: space(5), paddingTop: space(6) },
  kicker: { color: colors.orange, fontWeight: "700", letterSpacing: 1.2, fontSize: 12 },
  title: { fontSize: 32, fontWeight: "800", color: colors.ink, marginTop: space(2), lineHeight: 36 },
  lead: { color: colors.muted, fontSize: 15, lineHeight: 21, marginTop: space(3) },
  filter: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    marginTop: space(5),
    marginBottom: space(3),
    padding: space(3),
    backgroundColor: colors.card,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: colors.line,
  },
  filterText: { color: colors.ink, fontSize: 14, flex: 1, marginRight: space(2) },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: space(3),
    paddingVertical: space(3),
    borderBottomWidth: 1,
    borderBottomColor: colors.line,
  },
  avatar: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: colors.ink,
    alignItems: "center",
    justifyContent: "center",
  },
  avatarText: { color: colors.paper, fontWeight: "700" },
  rowTitle: { color: colors.ink, fontSize: 15, fontWeight: "600" },
  rowSub: { color: colors.muted, fontSize: 13, marginTop: 2 },
  chevron: { color: colors.muted, fontSize: 24 },
  error: { color: colors.orange, marginTop: space(6) },
});
