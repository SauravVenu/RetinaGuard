import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RetinaGuard — Diabetic Retinopathy Clinical Decision-Support",
  description:
    "Hospital-oriented explainable five-class diabetic retinopathy severity grading, OpenCV quality screening, Grad-CAM visual attribution, and clinical PDF reporting.",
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
