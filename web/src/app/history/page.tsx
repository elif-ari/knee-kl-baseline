"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";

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

const INFO_CARDS = [
  {
    label: "Veri Analitiği",
    desc: "Her tahmin, en son klinik araştırmalar ve yapay zeka modelleri ile desteklenir.",
    icon: (
      <svg
        width="20"
        height="20"
        viewBox="0 0 24 24"
        fill="none"
        stroke="#1e8fa8"
        strokeWidth="1.8"
      >
        <polyline points="22 7 13.5 15.5 8.5 10.5 2 17" />
        <polyline points="16 7 22 7 22 13" />
      </svg>
    ),
  },
  {
    label: "Süreç Takibi",
    desc: "İyileşme grafiğinizi zaman içinde gözlemleyerek motivasyonunuzu koruyun.",
    icon: (
      <svg
        width="20"
        height="20"
        viewBox="0 0 24 24"
        fill="none"
        stroke="#1e8fa8"
        strokeWidth="1.8"
      >
        <rect x="3" y="3" width="18" height="18" rx="2" />
        <path d="M3 9h18M9 21V9" />
      </svg>
    ),
  },
  {
    label: "Güvenli Veri",
    desc: "Tüm verileriniz uçtan uca şifrelenir ve gizlilik standartlarına uygun saklanır.",
    icon: (
      <svg
        width="20"
        height="20"
        viewBox="0 0 24 24"
        fill="none"
        stroke="#1e8fa8"
        strokeWidth="1.8"
      >
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
      </svg>
    ),
  },
];

export default function HistoryPage() {
  const router = useRouter();
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch("/api/history")
      .then((res) => res.json())
      .then((data) => {
        setPredictions(Array.isArray(data) ? data : []);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  return (
    <div className="min-h-screen p-8" style={{ background: "#f0f7fa" }}>
      {/* Header */}
      <div className="flex items-center justify-between mb-8">
        <h1 className="text-xl font-bold" style={{ color: "#1e8fa8" }}>
          Geçmiş Tahminler
        </h1>
      </div>

      {loading ? (
        <div
          className="flex items-center justify-center h-64 text-sm"
          style={{ color: "#7a9eac" }}
        >
          Yükleniyor...
        </div>
      ) : predictions.length === 0 ? (
        /* ── BOŞ STATE ── */
        <>
          {/* Merkez kart */}
          <div className="flex flex-col items-center justify-center mt-4 mb-10">
            {/* Görsel kutu */}
            <div
              className="w-52 h-52 rounded-2xl flex flex-col items-center justify-center mb-6"
              style={{ background: "white", border: "1px solid #d8edf4" }}
            >
              {/* Diz SVG illüstrasyonu */}
              <svg width="100" height="100" viewBox="0 0 100 100" fill="none">
                {/* Kemik üst */}
                <ellipse
                  cx="50"
                  cy="18"
                  rx="12"
                  ry="16"
                  fill="#cce8f0"
                  opacity="0.8"
                />
                <rect
                  x="44"
                  y="18"
                  width="12"
                  height="20"
                  fill="#cce8f0"
                  opacity="0.8"
                />
                {/* Kemik alt */}
                <ellipse
                  cx="50"
                  cy="82"
                  rx="10"
                  ry="14"
                  fill="#cce8f0"
                  opacity="0.8"
                />
                <rect
                  x="45"
                  y="58"
                  width="10"
                  height="24"
                  fill="#cce8f0"
                  opacity="0.8"
                />
                {/* Eklem */}
                <ellipse
                  cx="50"
                  cy="50"
                  rx="16"
                  ry="14"
                  fill="#5bc8d8"
                  opacity="0.5"
                />
                <ellipse
                  cx="50"
                  cy="50"
                  rx="10"
                  ry="9"
                  fill="#1e8fa8"
                  opacity="0.4"
                />
                {/* Spiral çizgiler */}
                <path
                  d="M30 30 Q20 50 30 70"
                  stroke="#5bc8d8"
                  strokeWidth="2"
                  fill="none"
                  opacity="0.7"
                  strokeLinecap="round"
                />
                <path
                  d="M70 28 Q82 50 70 72"
                  stroke="#5bc8d8"
                  strokeWidth="2"
                  fill="none"
                  opacity="0.7"
                  strokeLinecap="round"
                />
                <path
                  d="M28 45 Q50 35 72 45"
                  stroke="#a8dcea"
                  strokeWidth="1.5"
                  fill="none"
                  opacity="0.6"
                  strokeLinecap="round"
                />
                <path
                  d="M28 55 Q50 65 72 55"
                  stroke="#a8dcea"
                  strokeWidth="1.5"
                  fill="none"
                  opacity="0.6"
                  strokeLinecap="round"
                />
              </svg>
              <span
                className="text-xs font-semibold tracking-widest mt-2"
                style={{ color: "#7a9eac", letterSpacing: "0.15em" }}
              >
                HEALING & MOBILITY
              </span>
            </div>

            <h2
              className="text-2xl font-bold mb-3"
              style={{ color: "#1a3a4a" }}
            >
              Henüz tahmin yok
            </h2>
            <p
              className="text-sm text-center max-w-sm mb-7 leading-relaxed"
              style={{ color: "#7a9eac" }}
            >
              Klinik verilerinizi analiz ederek iyileşme sürecinizi takip etmeye
              başlayın. İlk analizinizi oluşturarak kişiselleştirilmiş
              tahminlerinize ulaşın.
            </p>

            <div className="flex items-center gap-4">
              <button
                onClick={() => router.push("/predict")}
                className="flex items-center gap-2 px-6 py-2.5 rounded-full text-sm font-semibold text-white hover:opacity-90 transition-opacity"
                style={{
                  background: "linear-gradient(135deg, #1e8fa8, #1e6b82)",
                  boxShadow: "0 4px 14px rgba(30,143,168,0.35)",
                }}
              >
                Yeni tahmin
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.5"
                >
                  <path d="M5 12h14M12 5l7 7-7 7" />
                </svg>
              </button>

            </div>
          </div>

          {/* Alt bilgi kartları */}
          <div className="grid grid-cols-3 gap-4 max-w-2xl mx-auto">
            {INFO_CARDS.map((card) => (
              <div
                key={card.label}
                className="bg-white rounded-2xl p-5"
                style={{ border: "1px solid #d8edf4" }}
              >
                <div
                  className="w-9 h-9 rounded-xl flex items-center justify-center mb-3"
                  style={{ background: "#eef8fb" }}
                >
                  {card.icon}
                </div>
                <div
                  className="text-sm font-semibold mb-1.5"
                  style={{ color: "#1a3a4a" }}
                >
                  {card.label}
                </div>
                <div
                  className="text-xs leading-relaxed"
                  style={{ color: "#7a9eac" }}
                >
                  {card.desc}
                </div>
              </div>
            ))}
          </div>
        </>
      ) : (
        /* ── DOLU STATE — tablo ── */
        <div className="max-w-3xl mx-auto">
          <div
            className="bg-white rounded-2xl overflow-hidden"
            style={{ border: "1px solid #d8edf4" }}
          >
            <table className="w-full text-sm">
              <thead>
                <tr style={{ borderBottom: "1px solid #d8edf4" }}>
                  {["Tarih", "Süre Tahmini"].map((h) => (
                    <th
                      key={h}
                      className="text-left px-5 py-3.5 text-xs font-semibold tracking-wide uppercase"
                      style={{ color: "#7a9eac" }}
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {predictions.map((p) => {
                  return (
                    <tr
                      key={p.id}
                      onClick={() =>
                        router.push(
                          `/result?score=${p.score}&durationMin=${p.durationMin}&durationMax=${p.durationMax}&confidence=${p.confidence}&id=${p.id}`,
                        )
                      }
                      className="cursor-pointer transition-colors"
                      style={{ borderBottom: "1px solid #eef8fb" }}
                      onMouseEnter={(e) =>
                        (e.currentTarget.style.background = "#f7fbfd")
                      }
                      onMouseLeave={(e) =>
                        (e.currentTarget.style.background = "transparent")
                      }
                    >
                      <td className="px-5 py-3.5" style={{ color: "#5a8fa0" }}>
                        {new Date(p.createdAt).toLocaleDateString("tr-TR")}
                      </td>

                      <td className="px-5 py-3.5" style={{ color: "#5a8fa0" }}>
                        {p.durationMin}–{p.durationMax} hafta
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="flex justify-end mt-4">
            <button
              onClick={() => router.push("/predict")}
              className="flex items-center gap-2 px-5 py-2.5 rounded-full text-sm font-semibold text-white hover:opacity-90 transition-opacity"
              style={{
                background: "linear-gradient(135deg, #1e8fa8, #1e6b82)",
                boxShadow: "0 4px 12px rgba(30,143,168,0.25)",
              }}
            >
              Yeni tahmin
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.5"
              >
                <path d="M5 12h14M12 5l7 7-7 7" />
              </svg>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
