import {
  View,
  Text,
  ScrollView,
  TouchableOpacity,
  StyleSheet,
  Image,
} from "react-native";
import { useLocalSearchParams, useRouter } from "expo-router";
import { useEffect, useState } from "react";
import * as SecureStore from "expo-secure-store";

export default function ResultScreen() {
  const router = useRouter();
  const params = useLocalSearchParams();

  const score = Number(params.score ?? 0);
  const durationMin = Number(params.durationMin ?? 0);
  const durationMax = Number(params.durationMax ?? 0);
  const confidence = Number(params.confidence ?? 0);
  const [overlay, setOverlay] = useState<string | null>(null);

  useEffect(() => {
    SecureStore.getItemAsync("lastOverlay").then(setOverlay);
  }, []);

  const confidencePercent =
    confidence > 0
      ? confidence <= 1
        ? Math.round(confidence * 100)
        : Math.round(confidence)
      : score > 0
        ? Math.round(score)
        : 70;

  const isGood = confidencePercent >= 70;
  const isLow = confidencePercent < 50;

  const banner = isGood
    ? {
      bg: "#f0fdf4",
      border: "#86efac",
      iconBg: "#dcfce7",
      iconColor: "#15803d",
      titleColor: "#166534",
      textColor: "#16a34a",
      label: "İyi iyileşme beklentisi",
      sub: "Model, süreçte iyi bir iyileşme öngörüyor.",
      icon: "✓",
    }
    : isLow
      ? {
        bg: "#fef2f2",
        border: "#fca5a5",
        iconBg: "#fee2e2",
        iconColor: "#dc2626",
        titleColor: "#991b1b",
        textColor: "#dc2626",
        label: "Düşük iyileşme beklentisi",
        sub: "Model, iyileşme sürecinizin yakından takip edilmesini öneriyor.",
        icon: "!",
      }
      : {
        bg: "#fffbeb",
        border: "#fcd34d",
        iconBg: "#fef9c3",
        iconColor: "#d97706",
        titleColor: "#92400e",
        textColor: "#d97706",
        label: "Orta düzey iyileşme beklentisi",
        sub: "Model, iyileşme sürecinin takip edilmesini öneriyor.",
        icon: "!",
      };

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      <Text style={styles.pageTitle}>Tahmin Sonucu</Text>
      <Text style={styles.pageSub}>Yapay zeka modelinin değerlendirmesi</Text>

      {/* Durum bildirimi */}
      <View
        style={[
          styles.banner,
          {
            backgroundColor: banner.bg,
            borderColor: banner.border,
          },
        ]}
      >
        <View style={[styles.bannerIcon, { backgroundColor: banner.iconBg }]}>
          <Text style={[styles.bannerIconText, { color: banner.iconColor }]}>
            {banner.icon}
          </Text>
        </View>

        <View style={styles.bannerRight}>
          <Text style={[styles.bannerTitle, { color: banner.titleColor }]}>
            {banner.label}
          </Text>
          <Text style={[styles.bannerSub, { color: banner.textColor }]}>
            {banner.sub}
          </Text>
        </View>
      </View>

      {/* Model çıktısı */}
      <View style={styles.card}>
        <Text style={styles.cardTitle}>Model çıktısı</Text>
        <View style={styles.outputRow}>
          <View style={styles.outputBox}>
            <Text style={styles.outputLabel}>TAHMİNİ İYİLEŞME SÜRESİ</Text>
            <Text style={styles.outputValue}>
              {durationMin}–{durationMax}
              <Text style={styles.outputUnit}> hafta</Text>
            </Text>
          </View>


        </View>
      </View>

      {/* Overlay görsel */}
      {overlay && (
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Modelin odaklandığı alan</Text>
          <Text style={styles.imageDescription}>
            Bu görsel, yapay zeka modelinin röntgen üzerinde tahmin yaparken
            odaklandığı bölgeleri gösterir.
          </Text>

          <View style={styles.imageFrame}>
            <Image
              source={{ uri: `data:image/jpeg;base64,${overlay}` }}
              style={styles.overlayImage}
              resizeMode="contain"
            />
          </View>
        </View>
      )}

      {/* Butonlar */}
      <View style={styles.buttons}>
        <TouchableOpacity
          style={styles.outlineBtn}
          onPress={() => router.push("/(app)/history")}
        >
          <Text style={styles.outlineBtnText}>Geçmişe git</Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={styles.button}
          onPress={() => router.push("/(app)/predict")}
        >
          <Text style={styles.buttonText}>Yeni tahmin →</Text>
        </TouchableOpacity>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#f0f7fa" },
  content: { padding: 20, paddingBottom: 40 },
  pageTitle: {
    fontSize: 28,
    fontWeight: "800",
    color: "#071225",
    marginBottom: 6,
  },
  pageSub: { fontSize: 14, color: "#7a9eac", marginBottom: 26 },
  banner: {
    borderRadius: 16,
    borderWidth: 1.2,
    padding: 20,
    flexDirection: "row",
    alignItems: "center",
    gap: 16,
    marginBottom: 20,
  },
  bannerIcon: {
    width: 50,
    height: 50,
    borderRadius: 25,
    alignItems: "center",
    justifyContent: "center",
  },
  bannerIconText: {
    fontSize: 22,
    fontWeight: "900",
  },
  bannerRight: { flex: 1 },
  bannerTitle: { fontSize: 16, fontWeight: "800", marginBottom: 6 },
  bannerSub: { fontSize: 13, lineHeight: 19 },
  card: {
    backgroundColor: "white",
    borderRadius: 16,
    padding: 20,
    borderWidth: 1,
    borderColor: "#d8edf4",
    marginBottom: 20,
  },
  cardTitle: {
    fontSize: 15,
    fontWeight: "800",
    color: "#071225",
    marginBottom: 18,
  },
  outputRow: { flexDirection: "row", gap: 12 },
  outputBox: {
    flex: 1,
    minHeight: 112,
    backgroundColor: "#f0f7fa",
    borderRadius: 12,
    padding: 16,
    borderWidth: 1,
    borderColor: "#d8edf4",
    justifyContent: "center",
  },
  outputLabel: {
    fontSize: 9,
    fontWeight: "800",
    color: "#7a9eac",
    letterSpacing: 0.8,
    marginBottom: 12,
  },
  outputValue: {
    fontSize: 26,
    fontWeight: "900",
    color: "#15384a",
    letterSpacing: -0.4,
  },
  outputUnit: { fontSize: 14, fontWeight: "400", color: "#7a9eac" },
  imageDescription: {
    fontSize: 13,
    color: "#7a9eac",
    lineHeight: 19,
    marginTop: -8,
    marginBottom: 16,
  },
  imageFrame: {
    width: "100%",
    height: 240,
    backgroundColor: "#f0f7fa",
    borderRadius: 12,
    borderWidth: 1,
    borderColor: "#d8edf4",
    overflow: "hidden",
    alignItems: "center",
    justifyContent: "center",
  },
  overlayImage: {
    width: "100%",
    height: "100%",
  },
  buttons: { flexDirection: "row", gap: 12 },
  outlineBtn: {
    flex: 1,
    height: 46,
    borderRadius: 23,
    borderWidth: 1.5,
    borderColor: "#d0e8f0",
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "white",
  },
  outlineBtnText: { fontSize: 14, fontWeight: "600", color: "#5a8fa0" },
  button: {
    flex: 1,
    height: 46,
    borderRadius: 23,
    backgroundColor: "#1e8fa8",
    alignItems: "center",
    justifyContent: "center",
  },
  buttonText: { color: "white", fontWeight: "700", fontSize: 15 },
});