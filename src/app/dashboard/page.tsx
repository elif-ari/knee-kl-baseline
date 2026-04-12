"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";

interface Prediction {
  id: string;
  score: number;
  durationMin: number;
  durationMax: number;
  createdAt: string;
}

export default function DashboardPage() {
  const router = useRouter();
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch("/api/history?patientId=hasta-001")
      .then((res) => res.json())
      .then((data) => {
        setPredictions(data);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  const latest = predictions[0];
  const daysSinceSurgery = latest
    ? Math.floor(
        (Date.now() -
          new Date(predictions[predictions.length - 1].createdAt).getTime()) /
          86400000,
      )
    : 0;

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-2xl mx-auto">
        <h1 className="text-xl font-medium text-gray-900 mb-1">Genel Bakış</h1>
        <p className="text-sm text-gray-500 mb-6">
          Ameliyat sonrası iyileşme özeti
        </p>

        {/* Metrik kartlar */}
        <div className="grid grid-cols-3 gap-3 mb-6">
          <div className="bg-gray-100 rounded-xl p-4">
            <div className="text-xs text-gray-500 mb-2">Son tahmin skoru</div>
            <div className="text-2xl font-medium text-gray-900">
              {loading ? "—" : latest ? `${latest.score}` : "—"}
              <span className="text-sm text-gray-400 font-normal">/100</span>
            </div>
            <div className="text-xs text-gray-400 mt-1">
              {latest
                ? new Date(latest.createdAt).toLocaleDateString("tr-TR")
                : "—"}
            </div>
          </div>

          <div className="bg-gray-100 rounded-xl p-4">
            <div className="text-xs text-gray-500 mb-2">Toplam tahmin</div>
            <div className="text-2xl font-medium text-gray-900">
              {loading ? "—" : predictions.length}
            </div>
            <div className="text-xs text-gray-400 mt-1">değerlendirme</div>
          </div>

          <div className="bg-gray-100 rounded-xl p-4">
            <div className="text-xs text-gray-500 mb-2">
              İlk tahinden bu yana
            </div>
            <div className="text-2xl font-medium text-gray-900">
              {loading ? "—" : daysSinceSurgery}
            </div>
            <div className="text-xs text-gray-400 mt-1">gün</div>
          </div>
        </div>

        {/* Trend */}
        <div className="bg-white border border-gray-200 rounded-xl p-5 mb-4">
          <h2 className="text-sm font-medium text-gray-700 mb-4">
            İyileşme trendi
          </h2>

          {loading ? (
            <div className="text-sm text-gray-400 text-center py-4">
              Yükleniyor...
            </div>
          ) : predictions.length === 0 ? (
            <div className="text-sm text-gray-400 text-center py-4">
              Henüz tahmin yok.
            </div>
          ) : (
            <div className="flex items-end gap-2 h-24">
              {[...predictions].reverse().map((p, i) => (
                <div
                  key={p.id}
                  className="flex-1 flex flex-col items-center gap-1"
                >
                  <div
                    className="w-full rounded-t-sm bg-green-400"
                    style={{ height: `${p.score}%`, minHeight: 4 }}
                  />
                  <div className="text-xs text-gray-400">{i + 1}. tahmin</div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Son tahmin özeti */}
        {latest && (
          <div className="bg-white border border-gray-200 rounded-xl p-5 mb-4">
            <h2 className="text-sm font-medium text-gray-700 mb-3">
              Son tahmin özeti
            </h2>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="text-xs text-gray-400 mb-1">Tahmini süre</div>
                <div className="text-base font-medium text-gray-900">
                  {latest.durationMin}–{latest.durationMax} hafta
                </div>
              </div>
              <div>
                <div className="text-xs text-gray-400 mb-1">Skor</div>
                <div className="text-base font-medium text-gray-900">
                  {latest.score}/100
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="flex justify-end">
          <button
            onClick={() => router.push("/predict")}
            className="px-5 h-9 text-sm bg-gray-900 text-white rounded-lg hover:bg-gray-700"
          >
            Yeni tahmin al →
          </button>
        </div>
      </div>
    </div>
  );
}
