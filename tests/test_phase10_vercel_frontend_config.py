"""Phase 10 Step 10.4: Vercel frontend same-origin proxy, API client, and security header tests."""

from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = REPO_ROOT / "frontend"


def test_next_config_defines_same_origin_proxy_and_security_headers() -> None:
    cfg = (FRONTEND_DIR / "next.config.mjs").read_text(encoding="utf-8")

    # Same-origin proxy rewrite using server-side BACKEND_INTERNAL_URL only
    assert "BACKEND_INTERNAL_URL" in cfg
    assert "NEXT_PUBLIC_" not in cfg.split("resolveBackendInternalUrl")[1].split("rewrites")[0].replace("NEXT_PUBLIC_", "", 1) or "process.env.NEXT_PUBLIC_" not in cfg
    assert 'source: "/api/backend/:path*"' in cfg
    assert "destination: `${backendInternalUrl}/:path*`" in cfg
    assert "onrender.com" not in cfg
    assert "poweredByHeader: false" in cfg

    # Security headers without duplicating on /api/backend/*
    assert 'source: "/((?!api/backend/).*)"' in cfg
    assert "X-Content-Type-Options" in cfg
    assert "X-Frame-Options" in cfg
    assert "Referrer-Policy" in cfg
    assert "Strict-Transport-Security" in cfg


def test_frontend_api_and_auth_services_use_relative_proxy_in_prod_and_no_localstorage_tokens() -> None:
    api_ts = (FRONTEND_DIR / "src" / "services" / "api.ts").read_text(encoding="utf-8")
    auth_ts = (FRONTEND_DIR / "src" / "services" / "auth.ts").read_text(encoding="utf-8")

    assert 'export const PROXY_API_BASE_URL = "/api/backend";' in api_ts
    assert 'if (env === "production")' in api_ts
    assert "return PROXY_API_BASE_URL;" in api_ts
    assert "onrender.com" not in api_ts
    assert "BACKEND_INTERNAL_URL" not in api_ts
    assert "SUPABASE_SERVICE_ROLE_KEY" not in api_ts

    # Auth client uses API_BASE_URL, HttpOnly cookies (credentials: include), CSRF header, zero localStorage
    assert 'import { API_BASE_URL } from "@/services/api";' in auth_ts
    assert 'credentials: "include"' in auth_ts
    assert "X-Requested-With" in auth_ts
    assert not re.search(r"\b(?:localStorage|sessionStorage)\s*\.\s*[A-Za-z_]", auth_ts)

    # Ensure no other frontend source file hardcodes a backend URL or leaks secrets
    for src_file in (FRONTEND_DIR / "src").rglob("*.ts*"):
        text = src_file.read_text(encoding="utf-8")
        assert "onrender.com" not in text, f"Hardcoded Render URL found in {src_file}"
        assert "SUPABASE_SERVICE_ROLE_KEY" not in text, f"Service role key reference in {src_file}"
        assert "BACKEND_INTERNAL_URL" not in text, f"Server-only env var referenced in browser code {src_file}"
        if src_file.name != "api.ts":
            assert not re.search(r"127\.0\.0\.1:8000|localhost:8000", text), (
                f"Direct backend URL found outside api.ts in {src_file}"
            )


def test_env_example_documents_backend_internal_url_without_secrets() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "BACKEND_INTERNAL_URL=" in env_example
    assert "NEXT_PUBLIC_BACKEND_INTERNAL_URL" not in env_example
