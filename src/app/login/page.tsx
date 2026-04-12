"use client";

import { useState } from "react";
import { signIn } from "next-auth/react";
import { useRouter } from "next/navigation";
import Link from "next/link";

export default function LoginPage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [form, setForm] = useState({ email: "", password: "" });
  const [error, setError] = useState("");

  async function handleSubmit() {
    if (!form.email || !form.password) {
      setError("Lütfen tüm alanları doldurun.");
      return;
    }

    setLoading(true);
    setError("");

    const res = await signIn("credentials", {
      email: form.email,
      password: form.password,
      redirect: false,
    });

    if (res?.error) {
      setError("Email veya şifre hatalı.");
      setLoading(false);
      return;
    }

    router.push("/dashboard");
  }

  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center p-6">
      <div className="w-full max-w-sm">
        <div className="mb-8">
          <div className="text-lg font-medium text-gray-900">KneeRecovery</div>
          <div className="text-sm text-gray-500 mt-1">Hesabına giriş yap</div>
        </div>

        <div className="bg-white border border-gray-200 rounded-xl p-6">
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

          <div className="mb-6">
            <label className="block text-xs text-gray-500 mb-1">Şifre</label>
            <input
              type="password"
              placeholder="········"
              value={form.password}
              onChange={(e) => setForm({ ...form, password: e.target.value })}
              onKeyDown={(e) => e.key === "Enter" && handleSubmit()}
              className="w-full h-9 border border-gray-200 rounded-lg px-3 text-sm focus:outline-none focus:ring-1 focus:ring-gray-400"
            />
          </div>

          {error && <div className="mb-4 text-xs text-red-500">{error}</div>}

          <button
            onClick={handleSubmit}
            disabled={loading}
            className="w-full h-9 text-sm bg-gray-900 text-white rounded-lg hover:bg-gray-700 disabled:opacity-50"
          >
            {loading ? "Giriş yapılıyor..." : "Giriş yap"}
          </button>
        </div>

        <p className="text-center text-xs text-gray-400 mt-4">
          Hesabın yok mu?{" "}
          <Link href="/register" className="text-gray-700 underline">
            Kayıt ol
          </Link>
        </p>
      </div>
    </div>
  );
}
