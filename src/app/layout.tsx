import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "RankLab — Explainable Job Recommendation",
  description: "A two-stage job recommendation and learning-to-rank research system. Explore hybrid retrieval, LambdaRank evaluation and explainable recommendations.",
  applicationName: "RankLab",
  metadataBase: new URL("https://ranklab.vercel.app"),
  openGraph: {
    title: "RankLab — Better matches. Measured, not guessed.",
    description: "Explore an explainable job recommendation system powered by hybrid retrieval and LightGBM LambdaRank.",
    type: "website",
  },
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
