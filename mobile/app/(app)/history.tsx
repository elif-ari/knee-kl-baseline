import {
  View,
  Image,
  Text,
  ScrollView,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
} from "react-native";
import { useEffect, useState } from "react";
import { useRouter } from "expo-router";
import * as SecureStore from "expo-secure-store";
import axios from "axios";
import { API_URL } from "../../constants/api";

interface Prediction {
  id: string;
  score: number;
  durationMin: number;
  durationMax: number;
  confidence: number;
  createdAt: string;
}

function getBadge(score: number) {
  if (score >= 70) return { label: "İyi", bg: "#dcfce7", color: "#15803d" };
  if (score >= 50) return { label: "Orta", bg: "#fef9c3", color: "#a16207" };
  return { label: "Düşük", bg: "#fee2e2", color: "#dc2626" };
}

function formatDate(date: string) {
  return new Date(date).toLocaleDateString("tr-TR", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
}

export default function HistoryScreen() {
  const router = useRouter();
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function load() {
      try {
        const token = await SecureStore.getItemAsync("token");
        const res = await axios.get(`${API_URL}/api/history`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        setPredictions(res.data);
      } catch {
      } finally {
        setLoading(false);
      }
    }

    load();
  }, []);

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      <Text style={styles.pageTitle}>Geçmiş Tahminler</Text>
      <Text style={styles.pageSub}>Tüm değerlendirmeleriniz</Text>

      {loading ? (
        <ActivityIndicator color="#1e8fa8" style={{ marginTop: 40 }} />
      ) : predictions.length === 0 ? (
        <View style={styles.empty}>
          <View style={styles.emptyImageBox}>
            <Image
              source={require("../../assets/logo-removebg-preview(1).png")}
              style={styles.emptyLogo}
              resizeMode="contain"
            />
          </View>

          <Text style={styles.emptyTitle}>Henüz tahmin yok</Text>

          <Text style={styles.emptyText}>
            Klinik verilerinizi analiz ederek iyileşme sürecinizi takip etmeye
            başlayın. İlk analizinizi oluşturarak kişiselleştirilmiş
            tahminlerinize ulaşın.
          </Text>

          <TouchableOpacity
            activeOpacity={0.85}
            style={styles.primaryButton}
            onPress={() => router.push("/(app)/predict")}
          >
            <Text style={styles.primaryButtonText}>Yeni tahmin al</Text>
            <Text style={styles.primaryButtonArrow}>→</Text>
          </TouchableOpacity>

          <View style={styles.infoCards}>
            {[
              {
                icon: "📊",
                label: "Veri Analitiği",
                desc: "Her tahmin, en son klinik araştırmalar ve yapay zeka modelleri ile desteklenir.",
              },
              {
                icon: "📈",
                label: "Süreç Takibi",
                desc: "İyileşme grafiğinizi zaman içinde gözlemleyerek motivasyonunuzu koruyun.",
              },
              {
                icon: "🛡️",
                label: "Güvenli Veri",
                desc: "Tüm verileriniz uçtan uca şifrelenir ve gizlilik standartlarına uygun saklanır.",
              },
            ].map((card) => (
              <View key={card.label} style={styles.infoCard}>
                <View style={styles.infoCardIcon}>
                  <Text style={{ fontSize: 18 }}>{card.icon}</Text>
                </View>

                <Text style={styles.infoCardLabel}>{card.label}</Text>
                <Text style={styles.infoCardDesc}>{card.desc}</Text>
              </View>
            ))}
          </View>
        </View>
      ) : (
        <View>
          <View style={styles.tableCard}>
            <View style={styles.tableHeader}>
              <Text style={styles.tableHeaderText}>TARİH</Text>
              <Text style={styles.tableHeaderText}>SÜRE TAHMİNİ</Text>
            </View>

            {predictions.map((p, index) => (
              <TouchableOpacity
                key={p.id}
                activeOpacity={0.75}
                style={[
                  styles.tableRow,
                  index === predictions.length - 1 && styles.tableRowLast,
                ]}
                onPress={() =>
                  router.push(
                    `/(app)/result?score=${p.score}&durationMin=${p.durationMin}&durationMax=${p.durationMax}&confidence=${p.confidence}&id=${p.id}`,
                  )
                }
              >
                <Text style={styles.tableDate}>{formatDate(p.createdAt)}</Text>

                <Text style={styles.tableDuration}>
                  {p.durationMin}–{p.durationMax} hafta
                </Text>
              </TouchableOpacity>
            ))}
          </View>

          <View style={styles.actionRow}>
            <TouchableOpacity
              activeOpacity={0.85}
              style={styles.compactButton}
              onPress={() => router.push("/(app)/predict")}
            >
              <Text style={styles.primaryButtonText}>Yeni tahmin al</Text>
              <Text style={styles.primaryButtonArrow}>→</Text>
            </TouchableOpacity>
          </View>
        </View>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#f0f7fa",
  },

  content: {
    padding: 20,
    paddingBottom: 40,
  },

  pageTitle: {
    fontSize: 26,
    fontWeight: "800",
    color: "#1a3a4a",
    marginBottom: 4,
  },

  pageSub: {
    fontSize: 13,
    color: "#7a9eac",
    marginBottom: 20,
  },

  empty: {
    alignItems: "center",
  },

  emptyImageBox: {
    width: 170,
    height: 170,
    borderRadius: 28,
    backgroundColor: "white",
    alignItems: "center",
    justifyContent: "center",
    borderWidth: 1,
    borderColor: "#d8edf4",
    marginBottom: 22,
    shadowColor: "#1a3a4a",
    shadowOffset: { width: 0, height: 10 },
    shadowOpacity: 0.08,
    shadowRadius: 18,
    elevation: 3,
  },

  emptyLogo: {
    width: 130,
    height: 130,
  },

  emptyTitle: {
    fontSize: 20,
    fontWeight: "800",
    color: "#1a3a4a",
    marginBottom: 10,
  },

  emptyText: {
    fontSize: 13,
    color: "#7a9eac",
    textAlign: "center",
    lineHeight: 21,
    marginBottom: 22,
    paddingHorizontal: 4,
  },

  primaryButton: {
    minWidth: 190,
    height: 52,
    paddingHorizontal: 24,
    borderRadius: 26,
    backgroundColor: "#1e8fa8",
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    alignSelf: "center",
    shadowColor: "#1e8fa8",
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.24,
    shadowRadius: 14,
    elevation: 5,
  },

  primaryButtonText: {
    color: "white",
    fontWeight: "800",
    fontSize: 15,
  },

  primaryButtonArrow: {
    color: "white",
    fontWeight: "800",
    fontSize: 18,
    marginLeft: 8,
    marginTop: -1,
  },

  infoCards: {
    width: "100%",
    gap: 10,
    marginTop: 28,
  },

  infoCard: {
    backgroundColor: "white",
    borderRadius: 16,
    padding: 16,
    borderWidth: 1,
    borderColor: "#d8edf4",
  },

  infoCardIcon: {
    width: 36,
    height: 36,
    borderRadius: 10,
    backgroundColor: "#eef8fb",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 10,
  },

  infoCardLabel: {
    fontSize: 14,
    fontWeight: "700",
    color: "#1a3a4a",
    marginBottom: 4,
  },

  infoCardDesc: {
    fontSize: 12,
    color: "#7a9eac",
    lineHeight: 18,
  },

  tableCard: {
    backgroundColor: "white",
    borderRadius: 18,
    borderWidth: 1,
    borderColor: "#d8edf4",
    overflow: "hidden",
    marginTop: 8,
  },

  tableHeader: {
    minHeight: 54,
    flexDirection: "row",
    alignItems: "center",
    borderBottomWidth: 1,
    borderBottomColor: "#d8edf4",
  },

  tableHeaderText: {
    flex: 1,
    paddingHorizontal: 18,
    fontSize: 12,
    fontWeight: "800",
    color: "#7a9eac",
    letterSpacing: 0.7,
  },

  tableRow: {
    minHeight: 62,
    flexDirection: "row",
    alignItems: "center",
    borderBottomWidth: 1,
    borderBottomColor: "#edf6f9",
  },

  tableRowLast: {
    borderBottomWidth: 0,
  },

  tableDate: {
    flex: 1,
    paddingHorizontal: 18,
    fontSize: 17,
    fontWeight: "500",
    color: "#5f7f8a",
  },

  tableDuration: {
    flex: 1,
    paddingHorizontal: 18,
    fontSize: 17,
    fontWeight: "500",
    color: "#5f7f8a",
  },

  actionRow: {
    alignItems: "flex-end",
    marginTop: 20,
  },

  compactButton: {
    minWidth: 185,
    height: 50,
    paddingHorizontal: 22,
    borderRadius: 25,
    backgroundColor: "#1e8fa8",
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    shadowColor: "#1e8fa8",
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.22,
    shadowRadius: 14,
    elevation: 5,
  },
});