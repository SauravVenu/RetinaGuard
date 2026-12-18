"""Phase 10 Step 10.6: Safe post-deployment smoke test for a RetinaGuard backend.

Verifies a deployed HTTPS RetinaGuard backend without sending real patient data,
without performing authenticated patient operations, and without printing secrets.

Checks performed:
  1. GET /health        -> HTTP 200, status='ok', trained checkpoint loaded,
                           production checkpoint_path redacted, baseline security headers.
  2. GET /health/ready  -> HTTP 200, status='ready', database='connected'
                           (distinguishes 503 DB unready from network unreachability).
  3. POST /predict      -> Unauthenticated synthetic 1x1 PNG upload rejected with HTTP 401.
  4. CORS policy        -> Unexpected untrusted Origin is NOT reflected or wildcarded.

Exit codes:
  0 -> All checks passed.
  1 -> One or more security, readiness, or contract checks failed.
  2 -> Backend was unreachable (DNS/connection/timeout error).

Usage:
  python scripts/smoke_test_deployment.py --base-url https://<your-backend>.onrender.com
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import sys
from typing import Optional

import httpx
from PIL import Image

UNTRUSTED_TEST_ORIGIN = "https://untrusted-origin-check.invalid"
REQUIRED_SECURITY_HEADERS: dict[str, str] = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "deny",
    "referrer-policy": "strict-origin-when-cross-origin",
}


@dataclass(frozen=True)
class SmokeCheckResult:
    name: str
    passed: bool
    detail: str
    unreachable: bool = False


def _make_tiny_synthetic_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(120, 80, 60)).save(buf, format="PNG")
    return buf.getvalue()


def _validate_base_url(base_url: str, *, allow_http_local: bool) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("--base-url must not be empty.")
    if cleaned.startswith("https://"):
        return cleaned
    if allow_http_local and cleaned.startswith(("http://127.0.0.1", "http://localhost", "http://testserver")):
        return cleaned
    raise ValueError(
        "Refusing non-HTTPS --base-url. Pass an https:// URL (or --allow-http-local for localhost testing)."
    )


def run_smoke_tests(
    base_url: str,
    *,
    timeout_seconds: float = 15.0,
    allow_http_local: bool = False,
    expect_production_redaction: bool = True,
    expect_trained_checkpoint: bool = True,
    http_client: Optional[httpx.Client] = None,
) -> tuple[int, list[SmokeCheckResult]]:
    """Run all non-destructive deployment smoke checks and return ``(exit_code, results)``."""
    target = _validate_base_url(base_url, allow_http_local=allow_http_local)
    is_https = target.startswith("https://")
    results: list[SmokeCheckResult] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout_seconds, follow_redirects=False)

    try:
        # 1. GET /health + security headers
        try:
            health_resp = client.get(f"{target}/health")
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            results.append(
                SmokeCheckResult(
                    name="backend_reachability",
                    passed=False,
                    detail=f"Backend unreachable ({type(exc).__name__}).",
                    unreachable=True,
                )
            )
            return 2, results

        if health_resp.status_code != 200:
            results.append(
                SmokeCheckResult(
                    name="health_endpoint",
                    passed=False,
                    detail=f"Expected HTTP 200 from /health, got {health_resp.status_code}.",
                )
            )
        else:
            try:
                hdata = health_resp.json()
            except ValueError:
                hdata = {}
            ok_status = hdata.get("status") == "ok"
            ok_ckpt = (not expect_trained_checkpoint) or (hdata.get("trained_checkpoint_loaded") is True)
            ok_redacted = (not expect_production_redaction) or (hdata.get("checkpoint_path") is None)
            if ok_status and ok_ckpt and ok_redacted:
                results.append(
                    SmokeCheckResult(
                        name="health_endpoint",
                        passed=True,
                        detail="HTTP 200, status=ok, checkpoint verified, path redacted.",
                    )
                )
            else:
                results.append(
                    SmokeCheckResult(
                        name="health_endpoint",
                        passed=False,
                        detail=(
                            f"Unexpected /health payload: status={hdata.get('status')!r}, "
                            f"trained_checkpoint_loaded={hdata.get('trained_checkpoint_loaded')!r}, "
                            f"checkpoint_path_redacted={hdata.get('checkpoint_path') is None}."
                        ),
                    )
                )

        # 2. Security headers on /health response
        missing_or_wrong: list[str] = []
        for hdr, expected_val in REQUIRED_SECURITY_HEADERS.items():
            actual_val = (health_resp.headers.get(hdr) or "").strip().lower()
            if actual_val != expected_val:
                missing_or_wrong.append(f"{hdr}={actual_val or '<missing>'}")
        if is_https and expect_production_redaction:
            hsts = (health_resp.headers.get("strict-transport-security") or "").strip().lower()
            if "max-age=" not in hsts:
                missing_or_wrong.append("strict-transport-security=<missing>")

        results.append(
            SmokeCheckResult(
                name="security_headers",
                passed=(len(missing_or_wrong) == 0),
                detail=(
                    "All required security headers present."
                    if not missing_or_wrong
                    else f"Header mismatch: {', '.join(missing_or_wrong)}"
                ),
            )
        )

        # 3. GET /health/ready
        try:
            ready_resp = client.get(f"{target}/health/ready")
            if ready_resp.status_code == 200:
                rdata = ready_resp.json()
                ready_ok = rdata.get("status") == "ready" and rdata.get("database") == "connected"
                results.append(
                    SmokeCheckResult(
                        name="readiness_endpoint",
                        passed=ready_ok,
                        detail=(
                            "HTTP 200, database connected."
                            if ready_ok
                            else f"Unexpected /health/ready body: {rdata}"
                        ),
                    )
                )
            else:
                results.append(
                    SmokeCheckResult(
                        name="readiness_endpoint",
                        passed=False,
                        detail=f"Database readiness failed: HTTP {ready_resp.status_code}.",
                    )
                )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            results.append(
                SmokeCheckResult(
                    name="readiness_endpoint",
                    passed=False,
                    detail=f"Backend unreachable on /health/ready ({type(exc).__name__}).",
                    unreachable=True,
                )
            )
            return 2, results

        # 4. Unauthenticated POST /predict must be rejected (HTTP 401)
        tiny_png = _make_tiny_synthetic_png()
        pred_resp = client.post(
            f"{target}/predict",
            files={"file": ("synthetic_check.png", tiny_png, "image/png")},
        )
        results.append(
            SmokeCheckResult(
                name="unauthenticated_predict_rejected",
                passed=(pred_resp.status_code == 401),
                detail=(
                    "Unauthenticated POST /predict rejected with HTTP 401."
                    if pred_resp.status_code == 401
                    else f"Expected HTTP 401 for unauthenticated POST /predict, got {pred_resp.status_code}."
                ),
            )
        )

        # 5. Unexpected CORS origin must NOT be accepted
        cors_resp = client.options(
            f"{target}/health",
            headers={
                "Origin": UNTRUSTED_TEST_ORIGIN,
                "Access-Control-Request-Method": "GET",
            },
        )
        acao = (cors_resp.headers.get("access-control-allow-origin") or "").strip()
        cors_ok = acao not in (UNTRUSTED_TEST_ORIGIN, "*")
        results.append(
            SmokeCheckResult(
                name="cors_rejects_untrusted_origin",
                passed=cors_ok,
                detail=(
                    "Untrusted Origin not allowed by CORS."
                    if cors_ok
                    else f"Untrusted Origin was permitted: Access-Control-Allow-Origin={acao!r}."
                ),
            )
        )

        all_passed = all(r.passed for r in results)
        return (0 if all_passed else 1), results
    finally:
        if owns_client:
            client.close()


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safe post-deployment smoke test for a RetinaGuard FastAPI backend."
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="Deployed HTTPS backend base URL (e.g. https://retinaguard-api.onrender.com).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-request HTTP timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--allow-http-local",
        action="store_true",
        help="Permit http://127.0.0.1 or http://localhost for local smoke testing only.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        exit_code, results = run_smoke_tests(
            args.base_url,
            timeout_seconds=args.timeout,
            allow_http_local=args.allow_http_local,
        )
    except ValueError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        return 1

    for r in results:
        status = "PASS" if r.passed else ("UNREACHABLE" if r.unreachable else "FAIL")
        print(f"[{status}] {r.name}: {r.detail}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
