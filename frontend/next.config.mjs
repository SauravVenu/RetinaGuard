/** @type {import('next').NextConfig} */

function resolveBackendInternalUrl() {
  const raw = (process.env.BACKEND_INTERNAL_URL || "").trim().replace(/\/+$/, "");
  if (raw) {
    if (!raw.startsWith("https://") && !raw.startsWith("http://")) {
      throw new Error(
        "BACKEND_INTERNAL_URL must start with https:// or http:// (server-side only; never use NEXT_PUBLIC_)."
      );
    }
    return raw;
  }
  // In local development, allow proxying /api/backend/* to local FastAPI if desired.
  // In production, never fall back to a hardcoded external backend hostname.
  if (process.env.NODE_ENV !== "production") {
    return "http://127.0.0.1:8000";
  }
  return null;
}

const nextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,

  async rewrites() {
    const backendInternalUrl = resolveBackendInternalUrl();
    if (!backendInternalUrl) {
      return [];
    }
    return [
      {
        source: "/api/backend/:path*",
        destination: `${backendInternalUrl}/:path*`,
      },
    ];
  },

  async headers() {
    const securityHeaders = [
      { key: "X-Content-Type-Options", value: "nosniff" },
      { key: "X-Frame-Options", value: "DENY" },
      { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
      {
        key: "Permissions-Policy",
        value: "camera=(), microphone=(), geolocation=()",
      },
    ];

    if (process.env.NODE_ENV === "production") {
      securityHeaders.push({
        key: "Strict-Transport-Security",
        value: "max-age=31536000; includeSubDomains",
      });
    }

    return [
      {
        // Apply to Next.js frontend routes only; /api/backend/* responses carry
        // FastAPI's own security headers without duplication or conflict.
        source: "/((?!api/backend/).*)",
        headers: securityHeaders,
      },
    ];
  },
};

export default nextConfig;
