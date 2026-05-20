"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useSession, signOut } from "next-auth/react";

const navItems = [
  {
    label: "Genel Bakış",
    href: "/dashboard",
    icon: (
      <svg
        className="w-4 h-4 flex-shrink-0"
        fill="none"
        stroke="currentColor"
        viewBox="0 0 24 24"
      >
        <rect x="3" y="3" width="7" height="7" rx="1" strokeWidth={1.5} />
        <rect x="14" y="3" width="7" height="7" rx="1" strokeWidth={1.5} />
        <rect x="3" y="14" width="7" height="7" rx="1" strokeWidth={1.5} />
        <rect x="14" y="14" width="7" height="7" rx="1" strokeWidth={1.5} />
      </svg>
    ),
  },
  {
    label: "Tahmin Al",
    href: "/predict",
    icon: (
      <svg
        className="w-4 h-4 flex-shrink-0"
        fill="none"
        stroke="currentColor"
        viewBox="0 0 24 24"
      >
        <rect x="3" y="3" width="18" height="18" rx="2" strokeWidth={1.5} />
        <path d="M3 9h18M9 21V9" strokeWidth={1.5} strokeLinecap="round" />
      </svg>
    ),
  },
  {
    label: "Geçmiş",
    href: "/history",
    icon: (
      <svg
        className="w-4 h-4 flex-shrink-0"
        fill="none"
        stroke="currentColor"
        viewBox="0 0 24 24"
      >
        <path
          d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"
          strokeWidth={1.5}
        />
        <path d="M3 3v5h5M12 7v5l4 2" strokeWidth={1.5} strokeLinecap="round" />
      </svg>
    ),
  },
];

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
}

export default function Sidebar({ collapsed, onToggle }: SidebarProps) {
  const pathname = usePathname();
  const router = useRouter();
  const { data: session } = useSession();

  const name = session?.user?.name ?? "Kullanıcı";
  const email = session?.user?.email ?? "";
  const initials = name
    .split(" ")
    .map((n: string) => n[0])
    .join("")
    .toUpperCase()
    .slice(0, 2);

  return (
    <div
      className="flex flex-col flex-shrink-0 transition-all duration-300"
      style={{
        width: collapsed ? "64px" : "208px",
        background: "white",
        borderRight: "1px solid #d8edf4",
        minHeight: "100vh",
      }}
    >
      {/* Logo + toggle */}
      <div className="flex items-start justify-between px-4 pt-5 pb-5">
        {!collapsed && (
          <div>
            <div
              className="text-xs font-black tracking-widest"
              style={{ color: "#1e6b82", letterSpacing: "0.12em" }}
            >
              KNEED
            </div>
            <div className="text-xs mt-0.5" style={{ color: "#7a9eac" }}>
              Recovery Journey
            </div>
          </div>
        )}
        <button
          onClick={onToggle}
          className="p-1 rounded-lg hover:bg-gray-100 transition-colors ml-auto"
          style={{ color: "#7a9eac" }}
          title={collapsed ? "Genişlet" : "Daralt"}
        >
          <svg
            className="w-4 h-4 transition-transform duration-300"
            style={{ transform: collapsed ? "rotate(180deg)" : "rotate(0deg)" }}
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={1.5}
              d="M15 19l-7-7 7-7"
            />
          </svg>
        </button>
      </div>

      {/* Nav */}
      <nav className="flex-1 px-3 flex flex-col gap-1">
        {navItems.map((item) => {
          const active = pathname === item.href;
          return (
            <Link
              key={item.href}
              href={item.href}
              title={collapsed ? item.label : undefined}
              className="flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-sm transition-all duration-150"
              style={{
                color: active ? "#1e8fa8" : "#5a8fa0",
                background: active ? "#eef8fb" : "transparent",
                fontWeight: active ? 600 : 400,
                border: "1.5px dashed",
                borderColor: active ? "#a8dcea" : "transparent",
              }}
            >
              {item.icon}
              {!collapsed && item.label}
            </Link>
          );
        })}
      </nav>

      {/* New Prediction butonu */}
      <div className="px-3 mb-4 mt-4">
        <button
          onClick={() => router.push("/predict")}
          className="flex items-center justify-center gap-2 w-full py-2.5 rounded-full text-sm font-semibold text-white hover:opacity-90 transition-opacity"
          style={{
            background: "linear-gradient(135deg, #1e8fa8, #1e6b82)",
            boxShadow: "0 4px 12px rgba(30,143,168,0.25)",
          }}
          title={collapsed ? "Yeni Tahmin" : undefined}
        >
          <svg
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.5"
          >
            <path d="M12 5v14M5 12h14" />
          </svg>
          {!collapsed && "Yeni Tahmin"}
        </button>
      </div>

      {/* Kullanıcı */}
      <div
        className="mx-3 mb-4 rounded-xl p-3 flex items-center gap-2.5"
        style={{ background: "#f0f7fa" }}
      >
        <div
          className="w-8 h-8 rounded-full flex items-center justify-center text-white text-xs font-bold flex-shrink-0"
          style={{ background: "linear-gradient(135deg, #1e8fa8, #1a3a4a)" }}
        >
          {initials}
        </div>
        {!collapsed && (
          <>
            <div className="min-w-0 flex-1">
              <div
                className="text-xs font-semibold truncate"
                style={{ color: "#1a3a4a" }}
              >
                {name}
              </div>
              <div className="text-xs truncate" style={{ color: "#7a9eac" }}>
                {email}
              </div>
            </div>
            <button
              onClick={() => signOut({ callbackUrl: "/login" })}
              className="shrink-0 p-1.5 rounded-lg hover:bg-white transition-colors"
              style={{ color: "#7a9eac" }}
              title="Çıkış yap"
            >
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
                <polyline points="16 17 21 12 16 7" />
                <line x1="21" y1="12" x2="9" y2="12" />
              </svg>
            </button>
          </>
        )}
      </div>
    </div>
  );
}
