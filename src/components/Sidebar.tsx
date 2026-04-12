"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useSession } from "next-auth/react";
import { signOut } from "next-auth/react";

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
        <circle cx="12" cy="12" r="9" strokeWidth={1.5} />
        <path d="M12 7v5l3 2" strokeWidth={1.5} strokeLinecap="round" />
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
        <circle cx="12" cy="12" r="9" strokeWidth={1.5} />
        <path d="M12 6v6H8" strokeWidth={1.5} strokeLinecap="round" />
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
  const { data: session } = useSession();

  const name = session?.user?.name ?? "Kullanıcı";
  const initials = name
    .split(" ")
    .map((n: string) => n[0])
    .join("")
    .toUpperCase()
    .slice(0, 2);

  return (
    <div
      className={`${collapsed ? "w-14" : "w-52"} bg-white border-r border-gray-100 flex flex-col flex-shrink-0 transition-all duration-200`}
    >
      {/* Logo + toggle */}
      <div className="px-3 py-5 border-b border-gray-100 flex items-center justify-between">
        {!collapsed && (
          <div>
            <div className="text-sm font-medium text-gray-900">
              KneeRecovery
            </div>
            <div className="text-xs text-gray-400 mt-0.5">
              İyileşme Takip Portalı
            </div>
          </div>
        )}
        <button
          onClick={onToggle}
          className="w-7 h-7 flex items-center justify-center rounded-lg hover:bg-gray-100 text-gray-400 flex-shrink-0"
        >
          <svg
            className="w-4 h-4"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            {collapsed ? (
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M9 5l7 7-7 7"
              />
            ) : (
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M15 19l-7-7 7-7"
              />
            )}
          </svg>
        </button>
      </div>

      {/* Nav */}
      <nav className="flex-1 px-2 py-3">
        {navItems.map((item) => {
          const active = pathname === item.href;
          return (
            <Link
              key={item.href}
              href={item.href}
              title={collapsed ? item.label : undefined}
              className={`flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-sm mb-0.5 transition-colors ${
                active
                  ? "bg-gray-100 text-gray-900 font-medium"
                  : "text-gray-500 hover:bg-gray-50 hover:text-gray-700"
              }`}
            >
              {item.icon}
              {!collapsed && item.label}
            </Link>
          );
        })}
      </nav>

      {/* Kullanıcı */}
      {/* Kullanıcı */}
      <div className="px-3 py-4 border-t border-gray-100">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-full bg-blue-100 flex items-center justify-center text-xs font-medium text-blue-700 flex-shrink-0">
            {initials}
          </div>
          {!collapsed && (
            <div className="overflow-hidden flex-1">
              <div className="text-xs font-medium text-gray-900 truncate">
                {name}
              </div>
              <div className="text-xs text-gray-400 truncate">
                {session?.user?.email ?? ""}
              </div>
            </div>
          )}
        </div>
        {!collapsed && (
          <button
            onClick={() => signOut({ callbackUrl: "/login" })}
            className="mt-3 w-full h-8 text-xs text-gray-500 border border-gray-200 rounded-lg hover:bg-gray-50 hover:text-gray-700 transition-colors"
          >
            Çıkış yap
          </button>
        )}
      </div>
    </div>
  );
}
