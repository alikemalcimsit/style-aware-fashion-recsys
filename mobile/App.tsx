import { StatusBar } from "expo-status-bar";
import { useState } from "react";
import { SafeAreaView, StyleSheet } from "react-native";
import { CustomerScreen } from "./src/screens/CustomerScreen";
import { RecommendScreen } from "./src/screens/RecommendScreen";
import { colors } from "./src/theme";
import { Customer } from "./src/types";

export default function App() {
  const [customer, setCustomer] = useState<Customer | null>(null);
  return (
    <SafeAreaView style={styles.root}>
      <StatusBar style="dark" />
      {customer ? (
        <RecommendScreen customer={customer} onBack={() => setCustomer(null)} />
      ) : (
        <CustomerScreen onPick={setCustomer} />
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.paper },
});
