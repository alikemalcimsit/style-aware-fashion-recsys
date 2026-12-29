import { Image, Pressable, StyleSheet, Text, View } from "react-native";
import { imageUrl } from "../api";
import { colors, space } from "../theme";
import { Item } from "../types";

type Props = {
  item: Item;
  width: number;
  onLike?: () => void;
  onDislike?: () => void;
};

export function ProductCard({ item, width, onLike, onDislike }: Props) {
  return (
    <View style={[styles.card, { width }]}>
      <View>
        <Image source={{ uri: imageUrl(item.article_id) }} style={styles.photo} resizeMode="contain" />
        <View style={styles.badges}>
          {item.is_new && <Text style={[styles.badge, styles.newBadge]}>YENİ</Text>}
          {item.bought_next_week && <Text style={[styles.badge, styles.hitBadge]}>ALDI ✓</Text>}
        </View>
      </View>
      <Text style={styles.name} numberOfLines={1}>{item.name}</Text>
      {item.reason ? <Text style={styles.reason} numberOfLines={2}>{item.reason}</Text> : null}
      {onLike && onDislike && (
        <View style={styles.actions}>
          <Pressable accessibilityLabel="Beğen" onPress={onLike} style={styles.action}>
            <Text style={styles.actionText}>👍</Text>
          </Pressable>
          <Pressable accessibilityLabel="Beğenme" onPress={onDislike} style={styles.action}>
            <Text style={styles.actionText}>👎</Text>
          </Pressable>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.card,
    borderRadius: 14,
    padding: space(2),
    borderWidth: 1,
    borderColor: colors.line,
  },
  photo: { width: "100%", aspectRatio: 0.8, borderRadius: 10, backgroundColor: "#F1EDE6" },
  badges: { position: "absolute", top: space(1.5), left: space(1.5), gap: space(1) },
  badge: {
    fontSize: 10,
    fontWeight: "700",
    letterSpacing: 0.6,
    color: "#fff",
    paddingHorizontal: space(1.5),
    paddingVertical: 2,
    borderRadius: 6,
    overflow: "hidden",
    alignSelf: "flex-start",
  },
  newBadge: { backgroundColor: colors.orange },
  hitBadge: { backgroundColor: colors.green },
  name: { marginTop: space(2), fontSize: 13, fontWeight: "600", color: colors.ink },
  reason: { marginTop: space(0.5), fontSize: 11.5, lineHeight: 15, color: colors.muted },
  actions: { flexDirection: "row", gap: space(2), marginTop: space(2) },
  action: {
    flex: 1,
    alignItems: "center",
    paddingVertical: space(1.5),
    borderRadius: 10,
    backgroundColor: colors.paper,
  },
  actionText: { fontSize: 16 },
});
