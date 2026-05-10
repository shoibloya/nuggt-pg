import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "paul-kg :: PG essays KG trainer",
  description: "Iteratively train a knowledge graph over Paul Graham's essays.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen">{children}</body>
    </html>
  );
}
