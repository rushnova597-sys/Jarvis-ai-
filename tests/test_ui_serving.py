"""Tests for the dashboard that the backend serves at ``/``.

Two things are worth protecting against regressions:

* The browser client and the server must agree on the handshake, otherwise the
  dashboard loads but never becomes usable (see ``tests/test_api.py`` for the
  platform acceptance test).
* The client assets are served from the same origin as the API, so a policy
  regression (an injected inline handler, a CDN script) would be exploitable
  against a privileged origin. The static assertions below fail the build if a
  dangerous sink is ever introduced.
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import CONTENT_SECURITY_POLICY, UI_DIR, create_app

UI_FILES = ("index.html", "styles.css", "app.js", "i18n.js")


def make_client() -> TestClient:
    return TestClient(create_app(Settings(_env_file=None, llm_provider="none")))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# The assets exist and are served
# --------------------------------------------------------------------------- #
def test_ui_directory_is_present() -> None:
    missing = [name for name in UI_FILES if not (UI_DIR / name).is_file()]
    assert missing == [], f"dashboard assets missing: {missing}"


def test_root_serves_the_dashboard() -> None:
    with make_client() as client:
        response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    # A real page, not a placeholder or an error string.
    assert "<title>JARVIS</title>" in body
    assert 'id="reactor"' in body
    assert 'id="waveform"' in body
    assert 'id="mic"' in body


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/styles.css", "text/css"),
        ("/app.js", "javascript"),
        ("/i18n.js", "javascript"),
    ],
)
def test_static_assets_are_served_with_a_usable_type(path: str, content_type: str) -> None:
    with make_client() as client:
        response = client.get(path)
    assert response.status_code == 200
    assert content_type in response.headers["content-type"]
    assert len(response.content) > 500, "asset looks truncated or empty"


def test_unknown_path_is_a_404() -> None:
    with make_client() as client:
        assert client.get("/definitely-not-a-file").status_code == 404


def test_api_routes_still_win_over_the_static_mount() -> None:
    """The root static mount is registered last, so it must not shadow the API."""
    with make_client() as client:
        health = client.get("/api/health")
        config = client.get("/api/v1/config")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert config.status_code == 200
    assert "speech" in config.json()


# --------------------------------------------------------------------------- #
# The static mount cannot escape its directory
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "path",
    [
        "/../backend/config.py",
        "/%2e%2e/backend/config.py",
        "/..%2fbackend%2fconfig.py",
        "/....//backend/config.py",
        "/../.env",
    ],
)
def test_path_traversal_cannot_read_backend_sources(path: str) -> None:
    with make_client() as client:
        response = client.get(path)
    assert response.status_code in (400, 404)
    # Nothing from the backend package may appear in the response.
    for needle in ("LLM_API_KEY", "llm_base_url", "BaseSettings", "jarvis_host"):
        assert needle not in response.text


# --------------------------------------------------------------------------- #
# Security headers
# --------------------------------------------------------------------------- #
def test_dashboard_sends_hardening_headers() -> None:
    with make_client() as client:
        headers = client.get("/").headers
    assert headers["content-security-policy"] == CONTENT_SECURITY_POLICY
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "no-referrer"
    assert "microphone=(self)" in headers["permissions-policy"]


def test_api_responses_are_hardened_too() -> None:
    with make_client() as client:
        headers = client.get("/api/health").headers
    assert headers["content-security-policy"] == CONTENT_SECURITY_POLICY
    assert headers["x-content-type-options"] == "nosniff"


def test_csp_denies_by_default_and_allows_no_unsafe_inline() -> None:
    directives = dict(
        part.split(" ", 1) for part in CONTENT_SECURITY_POLICY.split("; ") if " " in part
    )
    assert directives["default-src"] == "'none'"
    assert directives["script-src"] == "'self'"
    assert directives["style-src"] == "'self'"
    assert directives["connect-src"] == "'self'"
    assert directives["base-uri"] == "'none'"
    assert directives["form-action"] == "'none'"
    assert directives["frame-ancestors"] == "'none'"
    # unsafe-inline / unsafe-eval must never be granted.
    assert "unsafe" not in CONTENT_SECURITY_POLICY


def test_swagger_and_redoc_are_disabled() -> None:
    """They would load CDN script, which the CSP blocks anyway."""
    with make_client() as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404


# --------------------------------------------------------------------------- #
# Static analysis guards (these protect the CSP from becoming a lie)
# --------------------------------------------------------------------------- #
DANGEROUS_JS = (
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "eval(",
    "new Function",
    "setTimeout(\"",
    "setInterval(\"",
)


@pytest.mark.parametrize("needle", DANGEROUS_JS)
def test_client_javascript_contains_no_dangerous_sink(needle: str) -> None:
    for path in (UI_DIR / "app.js", UI_DIR / "i18n.js"):
        source = path.read_text(encoding="utf-8")
        # The only permitted mention is the comment that documents the rule.
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("*") or stripped.startswith("//"):
                continue
            assert needle not in stripped, f"{path.name} uses {needle}: {stripped}"


def test_index_has_no_inline_script_style_or_handler() -> None:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    # Every <script> must be an external same-origin file.
    for tag in re.findall(r"<script\b[^>]*>", html):
        assert "src=" in tag, f"inline script would be blocked by CSP: {tag}"
        assert "src=\"./" in tag, f"script must be a local asset: {tag}"
    assert "style=" not in html, "inline style attribute would be blocked by CSP"
    assert not re.search(r"\son[a-z]+\s*=", html), "inline event handler would be blocked"


def test_client_references_no_remote_origin() -> None:
    """A CDN reference would both break under CSP and leak user data."""
    for name in UI_FILES:
        text = (UI_DIR / name).read_text(encoding="utf-8")
        for match in re.findall(r"https?://[^\s\"'<>)]+", text):
            # A bare documentation URL inside a comment is harmless; an actual
            # resource reference is not. Leave comments out of the check.
            if re.search(rf"(src|href)\s*=\s*[\"']{re.escape(match)}", text):
                raise AssertionError(f"{name} loads a remote resource: {match}")


def test_client_validation_limits_match_the_server() -> None:
    """The input's maxlength must not exceed the server's transcript bound."""
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r'id="text-input"[^>]*maxlength="(\d+)"', html)
    assert match is not None, "composer input must declare a maxlength"
    assert int(match.group(1)) <= Settings(_env_file=None).ws_max_transcript_chars  # type: ignore[arg-type]
