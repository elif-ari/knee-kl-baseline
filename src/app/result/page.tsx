"use client";

import { useSearchParams, useRouter } from "next/navigation";
import { Suspense } from "react";

function ResultContent() {
  const params = useSearchParams();
  const router = useRouter();

  const score = Number(params.get("score") ?? 0);
  const durationMin = Number(params.get("durationMin") ?? 0);
  const durationMax = Number(params.get("durationMax") ?? 0);
  const confidence = Number(params.get("confidence") ?? 0);

  const isGood = score >= 70;

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-2xl mx-auto">
        <h1 className="text-xl font-medium text-gray-900 mb-1">
          Tahmin sonucu
        </h1>
        <p className="text-sm text-gray-500 mb-6">
          Yapay zeka modelinin değerlendirmesi
        </p>

        {/* Skor banner */}
        <div
          className={`rounded-xl p-5 mb-4 flex items-center gap-6 border ${
            isGood
              ? "bg-green-50 border-green-200"
              : "bg-amber-50 border-amber-200"
          }`}
        >
          <div
            className={`text-5xl font-medium ${isGood ? "text-green-700" : "text-amber-700"}`}
          >
            {score}
          </div>
          <div>
            <div
              className={`text-base font-medium ${isGood ? "text-green-800" : "text-amber-800"}`}
            >
              {isGood
                ? "İyi iyileşme beklentisi"
                : "Orta düzey iyileşme beklentisi"}
            </div>
            <div
              className={`text-sm mt-1 ${isGood ? "text-green-600" : "text-amber-600"}`}
            >
              {isGood
                ? "Model, süreçte iyi bir iyileşme öngörüyor."
                : "Model, iyileşme sürecinin takip edilmesini öneriyor."}
            </div>
            <div
              className={`mt-3 h-1.5 w-48 rounded-full ${isGood ? "bg-green-200" : "bg-amber-200"}`}
            >
              <div
                className={`h-1.5 rounded-full ${isGood ? "bg-green-600" : "bg-amber-500"}`}
                style={{ width: `${score}%` }}
              />
            </div>
          </div>
        </div>

        {/* Model çıktısı */}
        <div className="bg-white border border-gray-200 rounded-xl p-5 mb-4">
          <h2 className="text-sm font-medium text-gray-700 mb-4">
            Model çıktısı
          </h2>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <div className="text-xs text-gray-500 mb-1">
                Tahmini iyileşme süresi
              </div>
              <div className="text-lg font-medium text-gray-900">
                {durationMin}–{durationMax} hafta
              </div>
            </div>
            <div>
              <div className="text-xs text-gray-500 mb-1">
                Model güven skoru
              </div>
              <div className="text-lg font-medium text-gray-900">
                %{Math.round(confidence * 100)}
              </div>
            </div>
          </div>
        </div>

        {/* Butonlar */}
        <div className="flex justify-end gap-2">
          <button
            onClick={() => router.push("/history")}
            className="px-4 h-9 text-sm border border-gray-200 rounded-lg hover:bg-gray-50"
          >
            Geçmişe git
          </button>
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

export default function ResultPage() {
  return (
    <Suspense>
      <ResultContent />
    </Suspense>
  );
}
