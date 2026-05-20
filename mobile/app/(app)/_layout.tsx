import { useEffect, useState } from "react";
import { Stack, useRouter, usePathname } from "expo-router";
import * as SecureStore from "expo-secure-store";
import {
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  Alert,
  Platform,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { Ionicons } from "@expo/vector-icons";

function BottomNav() {
  const router = useRouter();
  const pathname = usePathname();
  const insets = useSafeAreaInsets();

  async function handleLogout() {
    Alert.alert("Çıkış Yap", "Hesabından çıkmak istediğine emin misin?", [
      { text: "İptal", style: "cancel" },
      {
        text: "Çıkış Yap",
        style: "destructive",
        onPress: async () => {
          await SecureStore.deleteItemAsync("token");
          router.replace("/(auth)/login");
        },
      },
    ]);
  }

  const tabs = [
    {
      href: "/dashboard",
      label: "Genel Bakış",
      icon: "grid-outline",
    },
    {
      href: "/predict",
      label: "Tahmin Al",
      icon: "time-outline",
    },
    {
      href: "/history",
      label: "Geçmiş",
      icon: "refresh-outline",
    },
  ];

  return (
    <View
      style={[
        styles.bottomNav,
        {
          paddingBottom:
            Platform.OS === "android" ? Math.max(insets.bottom, 18) : Math.max(insets.bottom, 12),
          minHeight:
            Platform.OS === "android" ? 68 + Math.max(insets.bottom, 18) : 66 + insets.bottom,
        },
      ]}
    >
      {tabs.map((tab) => {
        const active = pathname === tab.href;

        return (
          <TouchableOpacity
            key={tab.href}
            style={styles.navItem}
            activeOpacity={0.75}
            onPress={() => router.push(tab.href as any)}
          >
            <Ionicons
              name={tab.icon as any}
              size={22}
              color={active ? "#1e8fa8" : "#5a8fa0"}
            />

            <Text style={[styles.navLabel, active && styles.navLabelActive]}>
              {tab.label}
            </Text>
          </TouchableOpacity>
        );
      })}

      <TouchableOpacity
        style={styles.navItem}
        activeOpacity={0.75}
        onPress={handleLogout}
      >
        <Ionicons name="log-out-outline" size={23} color="#5a8fa0" />
        <Text style={styles.navLabel}>Çıkış</Text>
      </TouchableOpacity>
    </View>
  );
}

export default function AppLayout() {
  const router = useRouter();
  const [checked, setChecked] = useState(false);

  useEffect(() => {
    SecureStore.getItemAsync("token").then((token) => {
      if (!token) router.replace("/(auth)/login");
      else setChecked(true);
    });
  }, []);

  if (!checked) return null;

  return (
    <View style={styles.root}>
      <Stack screenOptions={{ headerShown: false }} />
      <BottomNav />
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: "#f0f7fa",
  },

  bottomNav: {
    flexDirection: "row",
    backgroundColor: "white",
    borderTopWidth: 1,
    borderTopColor: "#d8edf4",
    paddingTop: 10,
    paddingHorizontal: 2,
    alignItems: "flex-start",
  },

  navItem: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    gap: 4,
  },

  navLabel: {
    fontSize: 10,
    color: "#5a8fa0",
    fontWeight: "500",
  },

  navLabelActive: {
    color: "#1e8fa8",
    fontWeight: "700",
  },
});