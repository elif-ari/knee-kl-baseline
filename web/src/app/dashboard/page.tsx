"use client";

import { useEffect, useState } from "react";
import { useRouter, usePathname } from "next/navigation";
import Link from "next/link";

interface Prediction {
  id: string;
  score: number;
  durationMin: number;
  durationMax: number;
  createdAt: string;
}

const DAILY_TIPS = [
  "Bugün dizinizi zorlamadan hafif ekstansiyon hareketleri yapmanız, kan dolaşımını artırarak iyileşmeyi hızlandıracaktır.",
  "Günde 3 kez 10 dakikalık yürüyüş, kas gücünüzü korumanıza yardımcı olur.",
  "Egzersiz sonrası dizinize 15 dakika buz uygulamak şişliği azaltır.",
  "Yeterli uyku, doku onarımı için kritik öneme sahiptir. Gecelik 7-8 saat hedefleyin.",
  "Sıvı tüketiminizi artırın; iyi hidrasyon eklem sağlığını destekler.",
];
function getRecoveryScore(score: number) {
  return Math.max(0, Math.min(100, score));
}
export default function DashboardPage() {
  const router = useRouter();
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);
  const tip = DAILY_TIPS[new Date().getDay() % DAILY_TIPS.length];
  const chartPredictions = [...predictions].reverse();

  useEffect(() => {
    fetch("/api/history")
      .then((res) => res.json())
      .then((data) => {
        setPredictions(Array.isArray(data) ? data : []);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);


  const daysSinceLastPrediction =
    predictions.length > 0
      ? Math.floor(
        (Date.now() - new Date(predictions[0].createdAt).getTime()) / 86400000,
      )
      : 0;
  const latestScore = predictions.length > 0 ? predictions[0].score : 0;

  const statusText =
    latestScore >= 70 ? "İyi" : latestScore >= 50 ? "Orta" : "Dikkat";

  const statusDescription =
    predictions.length > 0 ? "Son analize göre" : "Henüz analiz yok";


  return (
    <div className="min-h-screen flex" style={{ background: "#f0f7fa" }}>
      {/* Ana içerik */}
      <main className="flex-1 p-8 overflow-auto">
        {/* Header */}
        <div className="flex items-start justify-between mb-7">
          <div>
            <h1 className="text-3xl font-bold" style={{ color: "#1a3a4a" }}>
              Genel Bakış
            </h1>
            <p className="text-sm mt-1" style={{ color: "#7a9eac" }}>
              Hoş geldiniz, iyileşme yolculuğunuzun detaylarını inceleyin.
            </p>
          </div>
        </div>

        {/* Metrik Kartlar */}
        <div className="grid grid-cols-3 gap-4 mb-6">


          {/* Toplam Tahmin */}
          <div
            className="bg-white rounded-2xl p-5"
            style={{ border: "1px solid #d8edf4" }}
          >
            <div className="flex items-center justify-between mb-3">
              <span
                className="text-xs font-semibold tracking-wide uppercase"
                style={{ color: "#1e8fa8" }}
              >
                Toplam Tahmin
              </span>
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="#1e8fa8"
                strokeWidth="2"
              >
                <rect x="3" y="3" width="18" height="18" rx="2" />
                <path d="M3 9h18M9 21V9" />
              </svg>
            </div>
            <div
              className="text-4xl font-bold mb-1"
              style={{ color: "#1a3a4a" }}
            >
              {loading ? "—" : predictions.length}
            </div>
            <div className="text-xs" style={{ color: "#7a9eac" }}>
              Son 3 ay içerisindeki analizler
            </div>
          </div>



          {/* Son Tahminden Bu Yana */}
          <div
            className="bg-white rounded-2xl p-5"
            style={{ border: "1px solid #d8edf4" }}
          >
            <div className="flex items-center justify-between mb-3">
              <span
                className="text-xs font-semibold tracking-wide uppercase"
                style={{ color: "#1e8fa8" }}
              >
                Son Tahminden Bu Yana
              </span>

              <div
                className="w-8 h-8 rounded-xl flex items-center justify-center"
                style={{ background: "#eef8fb" }}
              >
                <svg
                  width="17"
                  height="17"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="#1e8fa8"
                  strokeWidth="2.2"
                >
                  <rect x="3" y="4" width="18" height="17" rx="2" />
                  <path d="M16 2v4M8 2v4M3 10h18" />
                </svg>
              </div>
            </div>

            <div
              className="text-4xl font-bold mb-1 flex items-end gap-1"
              style={{ color: "#1a3a4a" }}
            >
              {loading ? "—" : daysSinceLastPrediction}
              <span
                className="text-lg font-medium mb-1"
                style={{ color: "#7a9eac" }}
              >
                Gün
              </span>
            </div>

            <div className="text-xs" style={{ color: "#7a9eac" }}>
              Son analiz kaydından itibaren geçen süre
            </div>
          </div>

          {/* Durum */}
          <div
            className="bg-white rounded-2xl p-5"
            style={{ border: "1px solid #d8edf4" }}
          >
            <div className="flex items-center justify-between mb-3">
              <span
                className="text-xs font-semibold tracking-wide uppercase"
                style={{ color: "#1e8fa8" }}
              >
                Durum
              </span>

              <div
                className="w-8 h-8 rounded-xl flex items-center justify-center"
                style={{ background: "#eef8fb" }}
              >
                <svg
                  width="17"
                  height="17"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="#1e8fa8"
                  strokeWidth="2.4"
                >
                  <path
                    d="M20 6L9 17l-5-5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
            </div>

            <div
              className="text-4xl font-bold mb-1"
              style={{ color: "#1a3a4a" }}
            >
              {loading ? "—" : statusText}
            </div>

            <div className="text-xs" style={{ color: "#7a9eac" }}>
              {loading ? "Yükleniyor..." : statusDescription}
            </div>
          </div>
        </div>

        {/* Alt bölüm */}
        <div className="grid grid-cols-3 gap-4">
          {/* İyileşme Trendi — 2/3 genişlik */}
          <div
            className="col-span-2 bg-white rounded-2xl p-6"
            style={{ border: "1px solid #d8edf4" }}
          >
            <div className="flex items-center justify-between mb-1">
              <div>
                <h2
                  className="text-base font-semibold"
                  style={{ color: "#1a3a4a" }}
                >
                  İyileşme trendi
                </h2>
                <p className="text-xs mt-0.5" style={{ color: "#7a9eac" }}>
                  Röntgen analizlerinize göre iyileşme skorunuzun zaman içindeki değişimi
                </p>
              </div>
              <span
                className="text-xs px-3 py-1 rounded-full font-medium"
                style={{ background: "#eef8fb", color: "#1e8fa8" }}
              >
                Son 30 Gün
              </span>
            </div>

            {loading ? (
              <div
                className="flex items-center justify-center h-40 text-sm"
                style={{ color: "#7a9eac" }}
              >
                Yükleniyor...
              </div>
            ) : predictions.length === 0 ? (
              <div className="flex flex-col items-center justify-center h-44 gap-3">
                <div
                  className="w-14 h-14 rounded-full flex items-center justify-center"
                  style={{ background: "#eef8fb" }}
                >
                  <svg
                    width="26"
                    height="26"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="#1e8fa8"
                    strokeWidth="1.5"
                  >
                    <polyline points="22 7 13.5 15.5 8.5 10.5 2 17" />
                    <circle cx="12" cy="12" r="1" fill="#1e8fa8" />
                  </svg>
                </div>
                <div className="text-center">
                  <p
                    className="text-sm font-medium"
                    style={{ color: "#1a3a4a" }}
                  >
                    Henüz tahmin yok
                  </p>
                  <p
                    className="text-xs mt-1 max-w-xs"
                    style={{ color: "#7a9eac" }}
                  >
                    Verilerinizi görselleştirmek ve iyileşme sürecinizi takip
                    etmek için ilk tahmininizi başlatın.
                  </p>
                </div>
                <button
                  onClick={() => router.push("/predict")}
                  className="px-6 py-2.5 rounded-full text-sm font-semibold text-white hover:opacity-90 transition-opacity"
                  style={{
                    background: "linear-gradient(135deg, #1e8fa8, #1e6b82)",
                    boxShadow: "0 4px 14px rgba(30,143,168,0.3)",
                  }}
                >
                  Yeni tahmin al →
                </button>
              </div>
            ) : (
              <div className="mt-4">
                {predictions.length === 1 && (
                  <p className="text-xs mb-3" style={{ color: "#7a9eac" }}>
                    Trend oluşması için en az iki analiz gerekir. İlk analiziniz başlangıç noktası olarak gösteriliyor.
                  </p>
                )}

                <div className="flex items-end gap-3 h-40">
                  {chartPredictions.map((p, i) => {
                    const recoveryScore = getRecoveryScore(p.score);

                    return (
                      <div
                        key={p.id}
                        className="flex-1 h-full flex flex-col items-center justify-end gap-2"
                      >
                        <div className="w-full h-32 flex items-end">
                          <div
                            className="w-full rounded-t-md transition-all"
                            title={`İyileşme skoru: ${recoveryScore}/100`}
                            style={{
                              height: `${recoveryScore}%`,
                              minHeight: recoveryScore === 0 ? 4 : 8,
                              background: "linear-gradient(to top, #1e6b82, #5bc8d8)",
                            }}
                          />
                        </div>

                        <div className="text-xs" style={{ color: "#7a9eac" }}>
                          {i + 1}.
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Günlük Tavsiye — 1/3 genişlik */}
          <div
            className="rounded-2xl p-5 flex flex-col justify-center min-h-[260px]"
            style={{
              background: "linear-gradient(135deg, #1e8fa8 0%, #1a3a4a 100%)"
            }}
          >

            <h3 className="text-base font-bold text-white mb-3">
              Günlük Tavsiye
            </h3>
            <p
              className="text-sm leading-relaxed max-w-[360px] mt-3"
              style={{ color: "rgba(255,255,255,0.85)" }}
            >
              "{tip}"
            </p>
          </div>
        </div>
      </main>
    </div>
  );
}
