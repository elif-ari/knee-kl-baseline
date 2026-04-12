"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

export default function PredictPage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [xrayFile, setXrayFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const [form, setForm] = useState({
    age: "",
    gender: "Kadın",
    height: "",
    weight: "",
    surgeryDate: "",
  });

  const bmi =
    form.height && form.weight
      ? (Number(form.weight) / (Number(form.height) / 100) ** 2).toFixed(1)
      : null;

  const bmiLabel = bmi
    ? Number(bmi) < 18.5
      ? "Zayıf"
      : Number(bmi) < 25
        ? "Normal"
        : Number(bmi) < 30
          ? "Fazla kilolu"
          : "Obez"
    : null;

  async function handleSubmit() {
    if (!form.age || !form.height || !form.weight || !form.surgeryDate) {
      alert("Lütfen tüm alanları doldurun.");
      return;
    }

    setLoading(true);

    try {
      const data = new FormData();
      data.append("age", form.age);
      data.append("gender", form.gender);
      data.append("height", form.height);
      data.append("weight", form.weight);
      data.append("surgeryDate", form.surgeryDate);
      data.append("patientId", "hasta-001");
      if (xrayFile) data.append("xray", xrayFile);

      const res = await fetch("/api/predict", {
        method: "POST",
        body: data,
      });

      const json = await res.json();

      if (!res.ok) throw new Error(json.error);

      const params = new URLSearchParams({
        score: json.prediction.score.toString(),
        durationMin: json.prediction.durationMin.toString(),
        durationMax: json.prediction.durationMax.toString(),
        confidence: json.prediction.confidence.toString(),
        id: json.prediction.id,
      });

      router.push(`/result?${params}`);
    } catch (err) {
      alert("Bir hata oluştu, tekrar deneyin.");
      console.error(err);
    } finally {
      setLoading(false);
    }
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) setXrayFile(file);
  }

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-2xl mx-auto">
        <h1 className="text-xl font-medium text-gray-900 mb-1">Yeni tahmin</h1>
        <p className="text-sm text-gray-500 mb-6">
          Bilgilerini girerek iyileşme tahminini al
        </p>

        <div className="bg-white border border-gray-200 rounded-xl p-5 mb-4">
          <h2 className="text-sm font-medium text-gray-700 mb-4">
            Hasta bilgileri
          </h2>

          <div className="grid grid-cols-3 gap-3 mb-3">
            <div>
              <label className="block text-xs text-gray-500 mb-1">Yaş</label>
              <input
                type="number"
                placeholder="65"
                value={form.age}
                onChange={(e) => setForm({ ...form, age: e.target.value })}
                className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-500 mb-1">
                Cinsiyet
              </label>
              <select
                value={form.gender}
                onChange={(e) => setForm({ ...form, gender: e.target.value })}
                className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
              >
                <option>Kadın</option>
                <option>Erkek</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-gray-500 mb-1">
                Ameliyat tarihi
              </label>
              <input
                type="date"
                value={form.surgeryDate}
                onChange={(e) =>
                  setForm({ ...form, surgeryDate: e.target.value })
                }
                className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 mb-3">
            <div>
              <label className="block text-xs text-gray-500 mb-1">
                Boy (cm)
              </label>
              <input
                type="number"
                placeholder="162"
                value={form.height}
                onChange={(e) => setForm({ ...form, height: e.target.value })}
                className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-500 mb-1">
                Kilo (kg)
              </label>
              <input
                type="number"
                placeholder="72"
                value={form.weight}
                onChange={(e) => setForm({ ...form, weight: e.target.value })}
                className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
              />
            </div>
          </div>

          {bmi && (
            <div className="bg-gray-50 rounded-lg px-3 py-2 text-sm text-gray-500">
              BKİ otomatik hesaplandı:{" "}
              <span className="font-medium text-gray-800">{bmi}</span> —{" "}
              {bmiLabel}
            </div>
          )}
        </div>

        <div className="bg-white border border-gray-200 rounded-xl p-5 mb-4">
          <h2 className="text-sm font-medium text-gray-700 mb-4">
            Röntgen görüntüsü
          </h2>

          {!xrayFile ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDrop}
              onClick={() => document.getElementById("xray-input")?.click()}
              className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
                dragOver ? "border-gray-400 bg-gray-50" : "border-gray-200"
              }`}
            >
              <p className="text-sm text-gray-500">
                Röntgen görüntüsünü sürükle bırak
              </p>
              <p className="text-xs text-gray-400 mt-1">
                PNG, JPG veya DICOM · maks. 20 MB
              </p>
              <input
                id="xray-input"
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => setXrayFile(e.target.files?.[0] ?? null)}
              />
            </div>
          ) : (
            <div className="flex items-center gap-3 bg-gray-50 rounded-lg px-3 py-2">
              <svg
                className="w-4 h-4 text-green-600"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={1.5}
                  d="M5 13l4 4L19 7"
                />
              </svg>
              <span className="text-sm text-gray-600">{xrayFile.name}</span>
              <span className="text-xs text-green-600 ml-auto">
                {(xrayFile.size / 1024 / 1024).toFixed(1)} MB
              </span>
              <button
                onClick={() => setXrayFile(null)}
                className="text-xs text-gray-400 hover:text-gray-600"
              >
                Kaldır
              </button>
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2">
          <button
            onClick={() =>
              setForm({
                age: "",
                gender: "Kadın",
                height: "",
                weight: "",
                surgeryDate: "",
              })
            }
            className="px-4 h-9 text-sm border border-gray-200 rounded-lg hover:bg-gray-50"
          >
            Temizle
          </button>
          <button
            onClick={handleSubmit}
            disabled={loading}
            className="px-5 h-9 text-sm bg-gray-900 text-white rounded-lg hover:bg-gray-700 disabled:opacity-50"
          >
            {loading ? "Hesaplanıyor..." : "Tahmin al →"}
          </button>
        </div>
      </div>
    </div>
  );
}
