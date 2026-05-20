"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";

function calculateAge(birthDate: string): number {
  const today = new Date();
  const birth = new Date(birthDate);
  let age = today.getFullYear() - birth.getFullYear();
  const m = today.getMonth() - birth.getMonth();
  if (m < 0 || (m === 0 && today.getDate() < birth.getDate())) age--;
  return age;
}

export default function RegisterPage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [form, setForm] = useState({
    name: "",
    email: "",
    password: "",
    passwordConfirm: "",
    birthDate: "",
    gender: "",
  });
  const [error, setError] = useState("");

  function validatePassword(p: string) {
    if (p.length < 8) return "Şifre en az 8 karakter olmalı";
    if (!/[A-Z]/.test(p)) return "Şifre en az bir büyük harf içermeli";
    if (!/[0-9]/.test(p)) return "Şifre en az bir rakam içermeli";
    return null;
  }



  async function handleSubmit() {
    setError("");
    if (
      !form.name ||
      !form.email ||
      !form.password ||
      !form.birthDate ||
      !form.gender
    ) {
      setError("Lütfen tüm alanları doldurun.");
      return;
    }
    if (form.password !== form.passwordConfirm) {
      setError("Şifreler eşleşmiyor.");
      return;
    }
    const pwError = validatePassword(form.password);
    if (pwError) {
      setError(pwError);
      return;
    }

    setLoading(true);
    try {
      const res = await fetch("/api/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: form.name,
          email: form.email,
          password: form.password,
          age: calculateAge(form.birthDate),
          gender: form.gender,
        }),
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

  const inputStyle = {
    border: "1.5px solid #d0e8f0",
    background: "#f7fbfd",
    color: "#1a3a4a",
  };

  return (
    <div
      className="min-h-screen flex flex-col items-center justify-between p-6"
      style={{
        background:
          "linear-gradient(160deg, #e8f4f8 0%, #daeef5 40%, #cce8f0 100%)",
      }}
    >
      <div className="flex-1 flex flex-col items-center justify-center w-full">
        {/* Logo */}
        <div className="flex flex-col items-center mb-6">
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
            Yeni Hesap Oluştur
          </h2>
          <p className="text-sm mb-6" style={{ color: "#7a9eac" }}>
            İyileşme yolculuğunuza bugün başlayın.
          </p>

          {/* Ad Soyad */}
          <div className="mb-4">
            <label
              className="block text-sm font-medium mb-1.5"
              style={{ color: "#1a3a4a" }}
            >
              Ad Soyad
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
                  <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
                  <circle cx="12" cy="7" r="4" />
                </svg>
              </span>
              <input
                type="text"
                placeholder="Ayşe Yılmaz"
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
                className="w-full h-11 pl-10 pr-3 rounded-xl text-sm focus:outline-none focus:ring-2"
                style={inputStyle}
              />
            </div>
          </div>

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
                style={inputStyle}
              />
            </div>
          </div>

          {/* Yaş & Cinsiyet */}
          <div className="grid grid-cols-2 gap-3 mb-4">
            <div>
              <label
                className="block text-sm font-medium mb-1.5"
                style={{ color: "#1a3a4a" }}
              >
                Doğum Tarihi
              </label>
              <input
                type="date"
                value={form.birthDate}
                max={new Date().toISOString().split("T")[0]}
                onChange={(e) =>
                  setForm({ ...form, birthDate: e.target.value })
                }
                className="w-full h-11 px-3 rounded-xl text-sm focus:outline-none focus:ring-2"
                style={inputStyle}
              />
            </div>
            <div>
              <label
                className="block text-sm font-medium mb-1.5"
                style={{ color: "#1a3a4a" }}
              >
                Cinsiyet
              </label>
              <select
                value={form.gender}
                onChange={(e) => setForm({ ...form, gender: e.target.value })}
                className="w-full h-11 px-3 rounded-xl text-sm focus:outline-none focus:ring-2"
                style={inputStyle}
              >
                <option value="">Seçiniz</option>
                <option value="Kadın">Kadın</option>
                <option value="Erkek">Erkek</option>
              </select>
            </div>
          </div>

          {/* Şifre & Tekrar */}
          <div className="grid grid-cols-2 gap-3 mb-4">
            <div>
              <label
                className="block text-sm font-medium mb-1.5"
                style={{ color: "#1a3a4a" }}
              >
                Şifre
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
                    <rect x="3" y="11" width="18" height="11" rx="2" />
                    <path d="M7 11V7a5 5 0 0 1 10 0v4" />
                  </svg>
                </span>
                <input
                  type="password"
                  placeholder="••••••••"
                  value={form.password}
                  onChange={(e) =>
                    setForm({ ...form, password: e.target.value })
                  }
                  className="w-full h-11 pl-10 pr-3 rounded-xl text-sm focus:outline-none focus:ring-2"
                  style={inputStyle}
                />
              </div>
            </div>
            <div>
              <label
                className="block text-sm font-medium mb-1.5"
                style={{ color: "#1a3a4a" }}
              >
                Şifre Tekrar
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
                    <rect x="3" y="11" width="18" height="11" rx="2" />
                    <path d="M7 11V7a5 5 0 0 1 10 0v4" />
                  </svg>
                </span>
                <input
                  type="password"
                  placeholder="••••••••"
                  value={form.passwordConfirm}
                  onChange={(e) =>
                    setForm({ ...form, passwordConfirm: e.target.value })
                  }
                  onKeyDown={(e) => e.key === "Enter" && handleSubmit()}
                  className="w-full h-11 pl-10 pr-3 rounded-xl text-sm focus:outline-none focus:ring-2"
                  style={inputStyle}
                />
              </div>
            </div>
          </div>

          {/* Şifre kuralı */}
          <div
            className="flex items-start gap-2 rounded-xl px-3 py-2 mb-4"
            style={{ background: "#f0f9fb", border: "1px solid #c8e8f0" }}
          >
            <svg
              className="w-4 h-4 mt-0.5 flex-shrink-0"
              style={{ color: "#1e8fa8" }}
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <circle cx="12" cy="12" r="9" strokeWidth={1.5} />
              <path
                d="M12 8v4M12 16h.01"
                strokeWidth={1.5}
                strokeLinecap="round"
              />
            </svg>
            <p className="text-xs" style={{ color: "#1e6b82" }}>
              Şifreniz en az 8 karakter uzunluğunda olmalı, en az bir büyük harf
              ve bir rakam içermelidir.
            </p>
          </div>

          {error && (
            <div className="mb-4 text-xs px-3 py-2 rounded-lg bg-red-50 text-red-500 border border-red-100">
              {error}
            </div>
          )}

          <button
            onClick={handleSubmit}
            disabled={loading}
            className="w-full h-11 rounded-full text-sm font-semibold text-white disabled:opacity-60 transition-opacity hover:opacity-90"
            style={{
              background: "linear-gradient(135deg, #1e8fa8 0%, #1e6b82 100%)",
              boxShadow: "0 4px 14px rgba(30,143,168,0.35)",
            }}
          >
            {loading ? "KAYDEDİLİYOR..." : "KAYIT OL"}
          </button>
        </div>

        <p className="text-xs mt-4" style={{ color: "#7a9eac" }}>
          Zaten hesabın var mı?{" "}
          <Link
            href="/login"
            className="underline font-medium"
            style={{ color: "#1e6b82" }}
          >
            Giriş yap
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