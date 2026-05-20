import type { Metadata } from "next";
import { Geist } from "next/font/google";
import "./globals.css";
import { SessionProvider } from "next-auth/react";
import LayoutClient from "@/components/LayoutClient";

const geist = Geist({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "KNEED",
  description: "Diz protezi iyileşme takip portalı",
  icons: {
    icon: "logo-removebg-preview(1).png"
  }
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="tr">
      <body className={geist.className}>
        <SessionProvider>
          <LayoutClient>{children}</LayoutClient>
        </SessionProvider>
      </body>
    </html>
  );
}
