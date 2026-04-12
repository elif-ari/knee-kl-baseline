"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";

export default function RegisterPage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [form, setForm] = useState({
    name: "",
    email: "",
    password: "",
  });

  async function handleSubmit() {
    if (!form.name || !form.email || !form.password) {
      setError("Lütfen tüm alanları doldurun.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const res = await fetch("/api/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });

      const json = await res.json();

      if (!res.ok) {
        setError(json.error ?? "Bir hata oluştu.");
        return;
      }

      router.push("/login");
    } catch {
      setError("Bir hata oluştu.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center p-6">
      <div className="w-full max-w-sm">
        <div className="mb-8">
          <div className="text-lg font-medium text-gray-900">KneeRecovery</div>
          <div className="text-sm text-gray-500 mt-1">Yeni hesap oluştur</div>
        </div>

        <div className="bg-white border border-gray-200 rounded-xl p-6">
          <div className="mb-4">
            <label className="block text-xs text-gray-500 mb-1">Ad Soyad</label>
            <input
              type="text"
              placeholder="Ayşe Yılmaz"
              value={form.name}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
              className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
            />
          </div>

          <div className="mb-4">
            <label className="block text-xs text-gray-500 mb-1">Email</label>
            <input
              type="email"
              placeholder="ayse@email.com"
              value={form.email}
              onChange={(e) => setForm({ ...form, email: e.target.value })}
              className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
            />
          </div>

          <div className="mb-4">
            <label className="block text-xs text-gray-500 mb-1">Şifre</label>
            <input
              type="password"
              placeholder="········"
              value={form.password}
              onChange={(e) => setForm({ ...form, password: e.target.value })}
              className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
            />
            <p className="text-xs text-gray-400 mt-1">
              En az 8 karakter, bir büyük harf, bir küçük harf ve bir rakam
              içermeli
            </p>
          </div>

          {error && (
            <div className="mb-4 bg-red-50 border border-red-200 rounded-lg px-3 py-2 text-xs text-red-600">
              {error}
            </div>
          )}

          <button
            onClick={handleSubmit}
            disabled={loading}
            className="w-full h-9 text-sm bg-gray-900 text-white rounded-lg hover:bg-gray-700 disabled:opacity-50"
          >
            {loading ? "Kaydediliyor..." : "Kayıt ol"}
          </button>
        </div>

        <p className="text-center text-xs text-gray-400 mt-4">
          Zaten hesabın var mı?{" "}
          <Link href="/login" className="text-gray-700 underline">
            Giriş yap
          </Link>
        </p>
      </div>
    </div>
  );
}
