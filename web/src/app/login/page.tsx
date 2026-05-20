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
    <div
      className="min-h-screen flex flex-col items-center justify-between p-6"
      style={{
        background:
          "linear-gradient(160deg, #e8f4f8 0%, #daeef5 40%, #cce8f0 100%)",
      }}
    >
      {/* Logo & Başlık */}
      <div className="flex-1 flex flex-col items-center justify-center w-full">
        <div className="flex flex-col items-center mb-6">
          {/* Logo kutusu */}
          <div className="mx-auto mb-4 flex items-center justify-center">
            <img
              src="/logo-removebg-preview(1).png"
              alt="KneeRecovery Logo"
              className="w-36 h-36 object-contain"
            />
          </div>
          <h1
            className="text-2xl font-bold tracking-tight"
            style={{ color: "#1e6b82" }}
          >
            KNEED
          </h1>
          <p className="text-sm mt-1" style={{ color: "#5a8fa0" }}>
            Yeniden hareket özgürlüğüne kavuşun
          </p>
        </div>

        {/* Kart */}
        <div className="w-full max-w-sm bg-white rounded-2xl shadow-sm p-7">
          <h2
            className="text-xl font-semibold mb-1"
            style={{ color: "#1a3a4a" }}
          >
            Hoş Geldiniz
          </h2>
          <p className="text-sm mb-6" style={{ color: "#7a9eac" }}>
            Lütfen klinik hesabınızla giriş yapın.
          </p>

          {/* Email */}
          <div className="mb-4">
            <label
              className="block text-sm font-medium mb-1.5"
              style={{ color: "#1a3a4a" }}
            >
              Email
            </label>
            <div className="relative">
              <span
                className="absolute left-3 top-1/2 -translate-y-1/2"
                style={{ color: "#5bc8d8" }}
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <rect x="2" y="4" width="20" height="16" rx="2" />
                  <path d="m2 7 10 7 10-7" />
                </svg>
              </span>
              <input
                type="email"
                placeholder="ayse@email.com"
                value={form.email}
                onChange={(e) => setForm({ ...form, email: e.target.value })}
                className="w-full h-11 pl-10 pr-3 rounded-xl text-sm focus:outline-none focus:ring-2"
                style={{
                  border: "1.5px solid #d0e8f0",
                  background: "#f7fbfd",
                  color: "#1a3a4a",
                  // @ts-ignore
                  "--tw-ring-color": "#5bc8d8",
                }}
              />
            </div>
          </div>

          {/* Şifre */}
          <div className="mb-6">
            <div className="flex justify-between items-center mb-1.5">
              <label
                className="text-sm font-medium"
                style={{ color: "#1a3a4a" }}
              >
                Şifre
              </label>
              <Link
                href="/forgot-password"
                className="text-xs hover:underline"
                style={{ color: "#1e8fa8" }}
              >
                Şifremi unuttum
              </Link>
            </div>
            <div className="relative">
              <span
                className="absolute left-3 top-1/2 -translate-y-1/2"
                style={{ color: "#5bc8d8" }}
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <rect x="3" y="11" width="18" height="11" rx="2" />
                  <path d="M7 11V7a5 5 0 0 1 10 0v4" />
                </svg>
              </span>
              <input
                type="password"
                placeholder="••••••••"
                value={form.password}
                onChange={(e) => setForm({ ...form, password: e.target.value })}
                onKeyDown={(e) => e.key === "Enter" && handleSubmit()}
                className="w-full h-11 pl-10 pr-3 rounded-xl text-sm focus:outline-none focus:ring-2"
                style={{
                  border: "1.5px solid #d0e8f0",
                  background: "#f7fbfd",
                  color: "#1a3a4a",
                  // @ts-ignore
                  "--tw-ring-color": "#5bc8d8",
                }}
              />
            </div>
          </div>

          {error && (
            <div className="mb-4 text-xs px-3 py-2 rounded-lg bg-red-50 text-red-500 border border-red-100">
              {error}
            </div>
          )}

          {/* Buton */}
          <button
            onClick={handleSubmit}
            disabled={loading}
            className="w-full h-11 rounded-full text-sm font-semibold text-white disabled:opacity-60 transition-opacity hover:opacity-90"
            style={{
              background: "linear-gradient(135deg, #1e8fa8 0%, #1e6b82 100%)",
              boxShadow: "0 4px 14px rgba(30,143,168,0.35)",
            }}
          >
            {loading ? "Giriş yapılıyor..." : "Giriş yap"}
          </button>
        </div>

        <p className="text-xs mt-4" style={{ color: "#7a9eac" }}>
          Hesabın yok mu?{" "}
          <Link
            href="/register"
            className="underline font-medium"
            style={{ color: "#1e6b82" }}
          >
            Kayıt ol
          </Link>
        </p>
      </div>

      {/* Footer */}
      <div
        className="flex items-center gap-2 text-xs pb-2"
        style={{ color: "#7a9eac" }}
      >
        <span className="flex items-center gap-1">
          <svg
            width="12"
            height="12"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
          >
            <circle cx="12" cy="12" r="10" />
            <path d="M2 12h20M12 2a15 15 0 0 1 0 20M12 2a15 15 0 0 0 0 20" />
          </svg>
          Türkçe
        </span>


      </div>
    </div>
  );
}
