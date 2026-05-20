import {
  View,
  Text,
  ScrollView,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  RefreshControl,
} from 'react-native';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useRouter } from 'expo-router';
import * as SecureStore from 'expo-secure-store';
import axios from 'axios';

import { API_URL } from '../../constants/api';

const PREDICT_ROUTE = '/(app)/predict';

const DAILY_TIPS = [
  'Bugün dizinizi zorlamadan hafif ekstansiyon hareketleri yapmanız, kan dolaşımını artırarak iyileşmeyi hızlandıracaktır.',
  'Günde 3 kez 10 dakikalık kısa yürüyüş, kas gücünüzü korumanıza yardımcı olabilir.',
  'Egzersiz sonrası dizinize 15 dakika buz uygulamak şişliği azaltmaya yardımcı olabilir.',
  'Yeterli uyku, doku onarımı için önemlidir. Gecelik 7-8 saat uyku hedefleyin.',
  'Sıvı tüketiminizi artırmak eklem sağlığınızı ve genel iyileşme sürecinizi destekler.',
];

interface Prediction {
  id: string;
  score: number;
  durationMin: number;
  durationMax: number;
  confidence?: number;
  createdAt: string;
}

export default function DashboardScreen() {
  const router = useRouter();

  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);

  const tip = DAILY_TIPS[new Date().getDay() % DAILY_TIPS.length];

  const loadDashboard = useCallback(async () => {
    try {
      const token = await SecureStore.getItemAsync('token');

      const res = await axios.get(`${API_URL}/api/history`, {
        headers: {
          Authorization: `Bearer ${token}`,
        },
      });

      const data = Array.isArray(res.data) ? res.data : [];

      const sorted = [...data].sort(
        (a, b) =>
          new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime(),
      );

      setPredictions(sorted);
    } catch (error: any) {
      console.log(
        'DASHBOARD LOAD ERROR:',
        error?.response?.data ?? error?.message,
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  const latest = predictions[0];

  const daysSinceLatest = useMemo(() => {
    if (!latest?.createdAt) return 0;

    return Math.floor(
      (Date.now() - new Date(latest.createdAt).getTime()) / 86400000,
    );
  }, [latest]);

  const averageScore = useMemo(() => {
    if (predictions.length === 0) return null;

    const total = predictions.reduce((sum, item) => sum + item.score, 0);
    return Math.round(total / predictions.length);
  }, [predictions]);

  const chartData = useMemo(() => {
    return [...predictions].reverse().slice(-5);
  }, [predictions]);

  function goToPredict() {
    router.push(PREDICT_ROUTE as any);
  }

  function onRefresh() {
    setRefreshing(true);
    loadDashboard();
  }

  function getScoreLabel(score?: number) {
    if (score == null) return 'Henüz veri yok';
    if (score >= 80) return 'Çok iyi';
    if (score >= 60) return 'İyi';
    if (score >= 40) return 'Orta';
    return 'Takip gerekli';
  }

  function formatDate(value?: string) {
    if (!value) return '-';

    return new Date(value).toLocaleDateString('tr-TR', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
    });
  }

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={styles.content}
      showsVerticalScrollIndicator={false}
      refreshControl={
        <RefreshControl
          refreshing={refreshing}
          onRefresh={onRefresh}
          tintColor="#1e8fa8"
        />
      }
    >
      <View style={styles.header}>
        <View style={styles.headerTextArea}>
          <Text style={styles.kicker}>KNEED</Text>
          <Text style={styles.pageTitle}>Genel Bakış</Text>
          <Text style={styles.pageSub}>
            İyileşme yolculuğunuzun özetini buradan takip edin.
          </Text>
        </View>


      </View>

      {loading ? (
        <View style={styles.loadingCard}>
          <ActivityIndicator color="#1e8fa8" />
          <Text style={styles.loadingText}>Dashboard yükleniyor...</Text>
        </View>
      ) : (
        <>


          <View style={styles.metricsRow}>
            <View style={styles.metricCard}>
              <View style={styles.metricIconBox}>
                <Text style={styles.metricIcon}>▦</Text>
              </View>

              <Text style={styles.metricLabel}>Toplam Tahmin</Text>
              <Text style={styles.metricValue}>{predictions.length}</Text>
              <Text style={styles.metricSub}>Kayıtlı analiz</Text>
            </View>

            <View style={styles.metricCard}>
              <View style={styles.metricIconBox}>
                <Text style={styles.metricIcon}>◷</Text>
              </View>

              <Text style={styles.metricLabel}>Son Tahminden</Text>
              <Text style={styles.metricValue}>
                {daysSinceLatest}
                <Text style={styles.metricUnit}> gün</Text>
              </Text>
              <Text style={styles.metricSub}>Geçen süre</Text>
            </View>
          </View>

          <View style={styles.metricsRow}>


            <View style={styles.metricCard}>
              <View style={styles.metricIconBox}>
                <Text style={styles.metricIcon}>✓</Text>
              </View>

              <Text style={styles.metricLabel}>Durum</Text>
              <Text style={styles.statusValue}>
                {getScoreLabel(latest?.score)}
              </Text>
              <Text style={styles.metricSub}>Son analize göre</Text>
            </View>
          </View>

          <View style={styles.card}>
            <View style={styles.header}>
              <View style={styles.headerTextArea}>
                <Text style={styles.kicker}>KNEED</Text>
                <Text style={styles.pageTitle}>İyileşme Trendi</Text>
                <Text style={styles.pageSub}>
                  İyileşme yolculuğunuzun özetini buradan takip edin.
                </Text>
              </View>
            </View>

            {chartData.length === 0 ? (
              <View style={styles.emptyBox}>
                <Text style={styles.emptyTitle}>Henüz tahmin yok</Text>
                <Text style={styles.emptyText}>
                  İlk tahmininizi aldıktan sonra iyileşme trendiniz burada
                  görünecek.
                </Text>

                <TouchableOpacity style={styles.secondaryButton} onPress={goToPredict}>
                  <Text style={styles.secondaryButtonText}>
                    Yeni tahmin al
                  </Text>
                </TouchableOpacity>
              </View>
            ) : (
              <View style={styles.chartArea}>
                {chartData.map((item, index) => {
                  const barHeight = Math.max((item.score / 100) * 120, 12);

                  return (
                    <View key={item.id} style={styles.barItem}>
                      <View style={styles.barTrack}>
                        <View style={[styles.bar, { height: barHeight }]} />
                      </View>


                      <Text style={styles.barLabel}>{index + 1}.</Text>
                    </View>
                  );
                })}
              </View>
            )}
          </View>

          <View style={styles.tipCard}>


            <Text style={styles.tipTitle}>Günlük Tavsiye</Text>
            <Text style={styles.tipText}>{tip}</Text>
          </View>

          {latest ? (
            <View style={styles.recentCard}>
              <Text style={styles.cardTitle}>Son Analiz Özeti</Text>

              <View style={styles.recentRow}>
                <Text style={styles.recentLabel}>Tahmin Tarihi</Text>
                <Text style={styles.recentValue}>
                  {formatDate(latest.createdAt)}
                </Text>
              </View>



              <View style={styles.recentRow}>
                <Text style={styles.recentLabel}>Tahmini Süre</Text>
                <Text style={styles.recentValue}>
                  {latest.durationMin}-{latest.durationMax} hafta
                </Text>
              </View>
            </View>
          ) : null}
        </>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#eef7fa',
  },

  content: {
    padding: 20,
    paddingTop: 28,
    paddingBottom: 40,
  },

  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: 20,
  },

  headerTextArea: {
    flex: 1,
    paddingRight: 16,
  },

  kicker: {
    fontSize: 12,
    fontWeight: '800',
    letterSpacing: 3,
    color: '#1e8fa8',
    marginBottom: 6,
  },

  pageTitle: {
    fontSize: 30,
    fontWeight: '900',
    color: '#123746',
    letterSpacing: -0.8,
  },

  pageSub: {
    fontSize: 14,
    color: '#6f98a8',
    marginTop: 4,
    lineHeight: 20,
  },

  headerAction: {
    width: 44,
    height: 44,
    borderRadius: 16,
    backgroundColor: '#1e8fa8',
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: '#1e8fa8',
    shadowOpacity: 0.22,
    shadowRadius: 12,
    elevation: 4,
  },

  headerActionText: {
    color: 'white',
    fontSize: 25,
    fontWeight: '800',
    marginTop: -2,
  },

  loadingCard: {
    backgroundColor: 'white',
    borderRadius: 22,
    padding: 28,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#d3ebf3',
  },

  loadingText: {
    marginTop: 10,
    color: '#6f98a8',
    fontSize: 13,
  },

  heroCard: {
    backgroundColor: '#1e8fa8',
    borderRadius: 28,
    padding: 22,
    marginBottom: 16,
    shadowColor: '#1e8fa8',
    shadowOpacity: 0.22,
    shadowRadius: 18,
    elevation: 5,
  },

  heroTop: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: 14,
  },

  heroLabel: {
    fontSize: 13,
    color: 'rgba(255,255,255,0.82)',
    fontWeight: '800',
    textTransform: 'uppercase',
    letterSpacing: 0.8,
    marginBottom: 8,
  },

  heroScore: {
    fontSize: 46,
    fontWeight: '900',
    color: 'white',
    letterSpacing: -1,
  },

  heroScoreUnit: {
    fontSize: 18,
    fontWeight: '600',
    color: 'rgba(255,255,255,0.75)',
  },

  heroBadge: {
    backgroundColor: 'rgba(255,255,255,0.16)',
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.2)',
  },

  heroBadgeText: {
    color: 'white',
    fontSize: 12,
    fontWeight: '800',
  },

  heroDescription: {
    color: 'rgba(255,255,255,0.86)',
    fontSize: 14,
    lineHeight: 21,
    marginBottom: 18,
  },

  heroButton: {
    height: 48,
    borderRadius: 18,
    backgroundColor: 'white',
    alignItems: 'center',
    justifyContent: 'center',
  },

  heroButtonText: {
    color: '#1e7f96',
    fontSize: 15,
    fontWeight: '900',
  },

  metricsRow: {
    flexDirection: 'row',
    gap: 12,
    marginBottom: 12,
  },

  metricCard: {
    flex: 1,
    backgroundColor: 'white',
    borderRadius: 22,
    padding: 16,
    borderWidth: 1,
    borderColor: '#d3ebf3',
  },

  metricIconBox: {
    width: 34,
    height: 34,
    borderRadius: 12,
    backgroundColor: '#e7f6fa',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 12,
  },

  metricIcon: {
    color: '#1e8fa8',
    fontSize: 17,
    fontWeight: '800',
  },

  metricLabel: {
    fontSize: 12,
    color: '#6f98a8',
    fontWeight: '800',
    marginBottom: 6,
  },

  metricValue: {
    fontSize: 28,
    color: '#123746',
    fontWeight: '900',
    letterSpacing: -0.5,
  },

  metricUnit: {
    fontSize: 13,
    color: '#6f98a8',
    fontWeight: '700',
  },

  metricSub: {
    fontSize: 11,
    color: '#8ab0bd',
    marginTop: 4,
  },

  statusValue: {
    fontSize: 20,
    color: '#123746',
    fontWeight: '900',
    marginTop: 5,
    marginBottom: 4,
  },

  card: {
    backgroundColor: 'white',
    borderRadius: 24,
    padding: 18,
    marginTop: 4,
    marginBottom: 14,
    borderWidth: 1,
    borderColor: '#d3ebf3',
  },

  cardHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    gap: 12,
    marginBottom: 18,
  },

  cardHeaderText: {
    flex: 1,
  },

  cardTitle: {
    fontSize: 18,
    fontWeight: '900',
    color: '#123746',
    letterSpacing: -0.2,
  },

  cardSub: {
    fontSize: 12,
    color: '#6f98a8',
    lineHeight: 18,
    marginTop: 3,
  },

  badge: {
    backgroundColor: '#e7f6fa',
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 6,
  },

  badgeText: {
    fontSize: 11,
    color: '#1e8fa8',
    fontWeight: '800',
  },

  emptyBox: {
    alignItems: 'center',
    paddingVertical: 24,
  },

  emptyTitle: {
    fontSize: 16,
    fontWeight: '900',
    color: '#123746',
    marginBottom: 6,
  },

  emptyText: {
    fontSize: 13,
    color: '#6f98a8',
    textAlign: 'center',
    lineHeight: 19,
    marginBottom: 14,
  },

  chartArea: {
    height: 170,
    flexDirection: 'row',
    alignItems: 'flex-end',
    justifyContent: 'space-between',
    paddingTop: 8,
  },

  barItem: {
    flex: 1,
    alignItems: 'center',
  },

  barTrack: {
    width: '70%',
    height: 120,
    borderRadius: 14,
    backgroundColor: '#edf7fa',
    justifyContent: 'flex-end',
    overflow: 'hidden',
  },

  bar: {
    width: '100%',
    borderTopLeftRadius: 14,
    borderTopRightRadius: 14,
    backgroundColor: '#1e8fa8',
  },

  barScore: {
    fontSize: 11,
    fontWeight: '800',
    color: '#123746',
    marginTop: 8,
  },

  barLabel: {
    fontSize: 11,
    color: '#8ab0bd',
    marginTop: 2,
  },

  tipCard: {
    backgroundColor: '#1d6f83',
    borderRadius: 26,
    padding: 22,
    marginBottom: 14,
  },

  tipIconBox: {
    width: 44,
    height: 44,
    borderRadius: 16,
    backgroundColor: 'rgba(255,255,255,0.14)',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 16,
  },

  tipIcon: {
    color: 'white',
    fontSize: 20,
    fontWeight: '900',
  },

  tipTitle: {
    color: 'white',
    fontSize: 19,
    fontWeight: '900',
    marginBottom: 10,
  },

  tipText: {
    color: 'rgba(255,255,255,0.9)',
    fontSize: 14,
    lineHeight: 22,
    fontWeight: '600',
  },

  recentCard: {
    backgroundColor: 'white',
    borderRadius: 24,
    padding: 18,
    borderWidth: 1,
    borderColor: '#d3ebf3',
  },

  recentRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 12,
    borderBottomWidth: 1,
    borderBottomColor: '#edf7fa',
  },

  recentLabel: {
    fontSize: 13,
    color: '#6f98a8',
    fontWeight: '700',
  },

  recentValue: {
    fontSize: 13,
    color: '#123746',
    fontWeight: '900',
  },

  secondaryButton: {
    height: 42,
    borderRadius: 21,
    backgroundColor: '#1e8fa8',
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 22,
  },

  secondaryButtonText: {
    color: 'white',
    fontWeight: '800',
    fontSize: 14,
  },
});