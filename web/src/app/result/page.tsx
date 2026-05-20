"use client";

import { useSearchParams, useRouter } from "next/navigation";
import { Suspense, useEffect, useState } from "react";

const TEAL = "#1e8fa8";
const TEAL_LIGHT = "#eef8fb";
const TEAL_DARK = "#1e6b82";
const TEAL_MID = "#7a9eac";

function ResultContent() {
  const params = useSearchParams();
  const router = useRouter();

  const score = Number(params.get("score") ?? 0);
  const durationMin = Number(params.get("durationMin") ?? 0);
  const durationMax = Number(params.get("durationMax") ?? 0);
  const predictionId = params.get("id");

  const [overlayBase64, setOverlayBase64] = useState<string | null>(null);

  useEffect(() => {
    if (!predictionId) return;
    async function fetchPredictionDetail() {
      try {
        const response = await fetch(`/api/predictions/${predictionId}`, {
          cache: "no-store",
        });
        if (!response.ok) return;
        const data = await response.json();
        setOverlayBase64(data.overlayBase64 ?? null);
      } catch {
        setOverlayBase64(null);
      }
    }
    fetchPredictionDetail();
  }, [predictionId]);

  const isGood = score >= 70;

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#f0f7fa",
        padding: "36px 44px",
        fontFamily: "'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        color: "#111827",
      }}
    >
      <div style={{ maxWidth: "680px", margin: "0 auto" }}>
        {/* Başlık */}
        <h1 style={{ fontSize: "28px", fontWeight: 600, marginBottom: "6px", color: "#111827", letterSpacing: "-0.3px" }}>
          Tahmin Sonucu
        </h1>
        <p style={{ fontSize: "13px", color: TEAL_MID, marginBottom: "28px" }}>
          Yapay zeka modelinin değerlendirmesi
        </p>

        {/* Skor banner */}
        <div
          style={{
            borderRadius: "14px",
            padding: "20px 24px",
            marginBottom: "16px",
            display: "flex",
            alignItems: "center",
            gap: "16px",
            background: isGood ? "#f0fdf4" : "#fffbeb",
            border: `0.5px solid ${isGood ? "#bbf7d0" : "#fde68a"}`,
          }}
        >
          {/* İkon */}
          <div
            style={{
              width: "40px",
              height: "40px",
              borderRadius: "50%",
              background: isGood ? "#dcfce7" : "#fef9c3",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              flexShrink: 0,
            }}
          >
            {isGood ? (
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#15803d" strokeWidth="2.5">
                <path d="M20 6L9 17l-5-5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            ) : (
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#a16207" strokeWidth="2.5">
                <path d="M12 9v4M12 17h.01" strokeLinecap="round" />
                <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" />
              </svg>
            )}
          </div>
          <div>
            <div style={{ fontSize: "14px", fontWeight: 600, color: isGood ? "#15803d" : "#a16207", marginBottom: "3px" }}>
              {isGood ? "İyi iyileşme beklentisi" : "Orta düzey iyileşme beklentisi"}
            </div>
            <div style={{ fontSize: "12px", color: isGood ? "#16a34a" : "#b45309" }}>
              {isGood
                ? "Model, süreçte iyi bir iyileşme öngörüyor."
                : "Model, iyileşme sürecinin takip edilmesini öneriyor."}
            </div>
          </div>
        </div>

        {/* Model çıktısı */}
        <div
          style={{
            background: "#ffffff",
            borderRadius: "14px",
            border: "0.5px solid #e2e8f0",
            padding: "24px 28px",
            marginBottom: "16px",
          }}
        >
          <p style={{ fontSize: "13px", fontWeight: 500, color: "#111827", marginBottom: "18px" }}>
            Model çıktısı
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "1fr", gap: "16px" }}>
            {/* İyileşme süresi */}
            <div
              style={{
                background: "#f0f7fa",
                borderRadius: "12px",
                padding: "16px 20px",
                border: "1px solid #d8edf4",
              }}
            >
              <p style={{ fontSize: "10px", fontWeight: 700, color: TEAL_MID, letterSpacing: "0.8px", textTransform: "uppercase", marginBottom: "8px" }}>
                Tahmini İyileşme Süresi
              </p>
              <p style={{ fontSize: "26px", fontWeight: 800, color: "#1a3a4a" }}>
                {durationMin}–{durationMax}
                <span style={{ fontSize: "14px", fontWeight: 400, color: TEAL_MID, marginLeft: "4px" }}>hafta</span>
              </p>
            </div>


          </div>
        </div>

        {/* Röntgen overlay */}
        {overlayBase64 && (
          <div
            style={{
              background: "#ffffff",
              borderRadius: "14px",
              border: "0.5px solid #e2e8f0",
              padding: "24px 28px",
              marginBottom: "16px",
            }}
          >
            <p style={{ fontSize: "13px", fontWeight: 500, color: "#111827", marginBottom: "6px" }}>
              Modelin odaklandığı alan
            </p>
            <p style={{ fontSize: "12px", color: TEAL_MID, marginBottom: "16px", lineHeight: 1.6 }}>
              Bu görsel, yapay zeka modelinin röntgen üzerinde tahmin yaparken odaklandığı bölgeleri gösterir.
            </p>
            <div style={{ borderRadius: "10px", overflow: "hidden", border: `1px solid ${TEAL}30`, background: "#f0f7fa" }}>
              <img
                src={`data:image/jpeg;base64,${overlayBase64}`}
                alt="Röntgen heatmap overlay"
                style={{ width: "100%", maxHeight: "420px", objectFit: "contain", display: "block" }}
              />
            </div>
          </div>
        )}

        {/* Butonlar */}
        <div style={{ display: "flex", justifyContent: "flex-end", gap: "10px", marginTop: "8px" }}>
          <button
            onClick={() => router.push("/history")}
            style={{
              height: "42px",
              padding: "0 22px",
              border: "0.5px solid #e2e8f0",
              borderRadius: "8px",
              background: "#ffffff",
              fontSize: "13px",
              cursor: "pointer",
              color: "#6b7280",
            }}
          >
            Geçmişe git
          </button>
          <button
            onClick={() => router.push("/predict")}
            style={{
              height: "42px",
              padding: "0 26px",
              borderRadius: "8px",
              border: "none",
              background: `linear-gradient(135deg, ${TEAL}, ${TEAL_DARK})`,
              color: "#ffffff",
              fontSize: "13px",
              fontWeight: 500,
              cursor: "pointer",
              boxShadow: "0 4px 12px rgba(30,143,168,0.25)",
            }}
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