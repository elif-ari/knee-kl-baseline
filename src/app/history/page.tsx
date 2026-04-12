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

export default function HistoryPage() {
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

  function getBadge(score: number) {
    if (score >= 70)
      return { label: "İyi", class: "bg-green-100 text-green-700" };
    if (score >= 50)
      return { label: "Orta", class: "bg-amber-100 text-amber-700" };
    return { label: "Düşük", class: "bg-red-100 text-red-700" };
  }

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-2xl mx-auto">
        <h1 className="text-xl font-medium text-gray-900 mb-1">
          Tahmin geçmişi
        </h1>
        <p className="text-sm text-gray-500 mb-6">Tüm değerlendirmeler</p>

        <div className="bg-white border border-gray-200 rounded-xl overflow-hidden">
          {loading ? (
            <div className="p-8 text-center text-sm text-gray-400">
              Yükleniyor...
            </div>
          ) : predictions.length === 0 ? (
            <div className="p-8 text-center text-sm text-gray-400">
              Henüz tahmin yok.{" "}
              <button
                onClick={() => router.push("/predict")}
                className="text-gray-700 underline"
              >
                İlk tahmini al
              </button>
            </div>
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-100">
                  <th className="text-left text-xs text-gray-400 font-medium px-4 py-3">
                    Tarih
                  </th>
                  <th className="text-left text-xs text-gray-400 font-medium px-4 py-3">
                    Skor
                  </th>
                  <th className="text-left text-xs text-gray-400 font-medium px-4 py-3">
                    Süre tahmini
                  </th>
                  <th className="text-left text-xs text-gray-400 font-medium px-4 py-3">
                    Durum
                  </th>
                </tr>
              </thead>
              <tbody>
                {predictions.map((p) => {
                  const badge = getBadge(p.score);
                  return (
                    <tr
                      key={p.id}
                      onClick={() =>
                        router.push(
                          `/result?score=${p.score}&durationMin=${p.durationMin}&durationMax=${p.durationMax}&confidence=${p.confidence}&id=${p.id}`,
                        )
                      }
                      className="border-b border-gray-50 hover:bg-gray-50 cursor-pointer"
                    >
                      <td className="px-4 py-3 text-gray-600">
                        {new Date(p.createdAt).toLocaleDateString("tr-TR")}
                      </td>
                      <td className="px-4 py-3 font-medium text-gray-900">
                        {p.score}/100
                      </td>
                      <td className="px-4 py-3 text-gray-600">
                        {p.durationMin}–{p.durationMax} hafta
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`px-2 py-1 rounded-md text-xs font-medium ${badge.class}`}
                        >
                          {badge.label}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        <div className="flex justify-end mt-4">
          <button
            onClick={() => router.push("/predict")}
            className="px-5 h-9 text-sm bg-gray-900 text-white rounded-lg hover:bg-gray-700"
          >
            Yeni tahmin →
          </button>
        </div>
      </div>
    </div>
  );
}
