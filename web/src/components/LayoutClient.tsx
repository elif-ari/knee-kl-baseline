"use client";

import { usePathname } from "next/navigation";
import { useState } from "react";
import Sidebar from "./Sidebar";

const noSidebarPages = ["/login", "/register"];

export default function LayoutClient({
  children,
}: {
  children: React.ReactNode;
}) {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);

  const showSidebar = !noSidebarPages.includes(pathname);

  return (
    <div className="flex h-screen" style={{ background: "#f0f7fa" }}>
      {showSidebar && (
        <Sidebar
          collapsed={collapsed}
          onToggle={() => setCollapsed(!collapsed)}
        />
      )}
      <main className="flex-1 overflow-y-auto">{children}</main>
    </div>
  );
}
