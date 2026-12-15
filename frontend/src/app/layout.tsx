import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RetinaGuard — Explainable DR Screening Prototype",
  description:
    "Educational diabetic retinopathy five-class severity grading and Grad-CAM visual inspection prototype.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
