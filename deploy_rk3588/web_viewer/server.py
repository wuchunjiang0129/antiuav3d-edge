#!/usr/bin/env python3
"""Self-contained HTTP server for the RK3588 E2E 3D perception web viewer.

Serves static UI assets (index.html, styles.css, app.js), offline replay JSON
traces + frame images from --data-dir, and reverse-proxies RK3588 live camera
endpoints from --rk-live-url using only the Python standard library.
"""

import argparse
import json
import mimetypes
import os
import posixpath
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

# Direct LAN opener (bypasses system HTTP/HTTPS proxy settings on Windows)
DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LIVE_PROXY_TIMEOUT_SEC = 3.0


def resolve_data_dir(raw_data_dir: str) -> Path:
    """Resolve --data-dir relative to CWD if present, else relative to script dir."""
    candidate = Path(raw_data_dir)
    if candidate.is_absolute():
        return candidate.resolve()
    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (SCRIPT_DIR / candidate).resolve()


def is_within_directory(base: Path, target: Path) -> bool:
    """Python 3.8+ safe path containment check."""
    try:
        base_str = os.path.abspath(str(base))
        target_str = os.path.abspath(str(target))
        return os.path.commonpath([base_str, target_str]) == base_str
    except ValueError:
        return False


class ViewerRequestHandler(BaseHTTPRequestHandler):
    """Serves viewer static assets, replay telemetry traces, and RK3588 live proxy."""

    protocol_version = "HTTP/1.1"
    data_dir: Path = SCRIPT_DIR / "data"
    rk_live_url: str = "http://192.168.1.131:8770"

    def log_message(self, fmt: str, *args) -> None:  # noqa: D401
        # Keep console output concise and avoid noisy per-frame polling logs.
        path = getattr(self, "path", "")
        if (
            path.startswith("/frames/")
            or path.startswith("/api/live/state")
            or path.startswith("/api/live/frame.jpg")
        ):
            return
        print(f"[web_viewer] {self.address_string()} - {fmt % args}")

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        cache_control: str = "no-store, no-cache, must-revalidate",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        if "no-store" in cache_control:
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            raw,
            content_type="application/json; charset=utf-8",
            status=status,
            cache_control="no-store, no-cache, must-revalidate",
        )

    def _serve_file(
        self,
        file_path: Path,
        content_type: str,
        cache_control: str = "no-store, no-cache, must-revalidate",
    ) -> None:
        if not file_path.is_file():
            self._send_json(
                {"error": "File not found", "path": file_path.name},
                status=HTTPStatus.NOT_FOUND,
            )
            return
        try:
            data = file_path.read_bytes()
        except OSError as exc:
            self._send_json(
                {"error": f"Failed to read file: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_bytes(
            data,
            content_type=content_type,
            status=HTTPStatus.OK,
            cache_control=cache_control,
        )

    def _proxy_live(
        self,
        upstream_path: str,
        method: str = "GET",
        query: str = "",
        body: bytes = None,
        default_content_type: str = "application/json; charset=utf-8",
    ) -> None:
        base = self.rk_live_url.rstrip("/")
        url = f"{base}{upstream_path}"
        if query:
            url = f"{url}?{query}"

        headers = {"Accept": "*/*"}
        if method == "POST":
            headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
            if body is None:
                body = b""

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with DIRECT_OPENER.open(req, timeout=LIVE_PROXY_TIMEOUT_SEC) as resp:
                resp_body = resp.read()
                resp_ct = resp.headers.get("Content-Type") or default_content_type
                self._send_bytes(
                    resp_body,
                    content_type=resp_ct,
                    status=resp.status,
                    cache_control="no-store, no-cache, must-revalidate",
                )
        except urllib.error.HTTPError as exc:
            try:
                err_raw = exc.read()
                err_text = err_raw.decode("utf-8", errors="replace")
            except Exception:
                err_text = str(exc)
            self._send_json(
                {
                    "ok": False,
                    "error": f"RK3588 upstream HTTP {exc.code}",
                    "detail": err_text[:400],
                    "upstream": url,
                },
                status=HTTPStatus.BAD_GATEWAY,
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            self._send_json(
                {
                    "ok": False,
                    "error": f"RK3588 live server unreachable: {reason}",
                    "upstream": url,
                },
                status=HTTPStatus.SERVICE_UNAVAILABLE,
            )

    def _handle_get_or_head(self) -> None:
        parsed = urlparse(self.path)
        req_path = posixpath.normpath(unquote(parsed.path))
        if not req_path.startswith("/"):
            req_path = "/" + req_path

        # 1. Static UI assets from web_viewer directory
        if req_path in STATIC_FILES:
            filename, mime = STATIC_FILES[req_path]
            self._serve_file(
                SCRIPT_DIR / filename,
                content_type=mime,
                cache_control="no-store, no-cache, must-revalidate",
            )
            return

        # 2. RK3588 Live Reverse-Proxy GET Endpoints
        if req_path == "/api/live/health":
            self._proxy_live("/health", method="GET", query=parsed.query)
            return

        if req_path == "/api/live/state":
            self._proxy_live("/live/state.json", method="GET", query=parsed.query)
            return

        if req_path == "/api/live/frame.jpg":
            self._proxy_live(
                "/live/frame.jpg",
                method="GET",
                query=parsed.query,
                default_content_type="image/jpeg",
            )
            return

        # 3. Primary offline trace JSON (no-cache so updated runs appear immediately)
        if req_path in ("/viewer_trace.json", "/api/trace", "/data/viewer_trace.json"):
            trace_path = self.data_dir / "viewer_trace.json"
            if not trace_path.is_file():
                self._send_json(
                    {
                        "error": "viewer_trace.json not found",
                        "expected_path": str(trace_path),
                    },
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self._serve_file(
                trace_path,
                content_type="application/json; charset=utf-8",
                cache_control="no-store, no-cache, must-revalidate",
            )
            return

        # 4. Optional Before/After comparison JSON
        if req_path in ("/before_after.json", "/api/before_after", "/data/before_after.json"):
            ba_path = self.data_dir / "before_after.json"
            if not ba_path.is_file():
                self._send_json({}, status=HTTPStatus.OK)
                return
            self._serve_file(
                ba_path,
                content_type="application/json; charset=utf-8",
                cache_control="no-store, no-cache, must-revalidate",
            )
            return

        # 5. Health / metadata status endpoint
        if req_path == "/api/status":
            trace_path = self.data_dir / "viewer_trace.json"
            ba_path = self.data_dir / "before_after.json"
            self._send_json(
                {
                    "ok": True,
                    "data_dir": str(self.data_dir),
                    "rk_live_url": self.rk_live_url,
                    "has_trace": trace_path.is_file(),
                    "has_before_after": ba_path.is_file(),
                },
                status=HTTPStatus.OK,
            )
            return

        # 6. Frame images & data-dir relative assets (e.g. /frames/frame_0000.jpg)
        if req_path.startswith("/frames/") or req_path.startswith("/data/"):
            rel_str = req_path[6:] if req_path.startswith("/data/") else req_path[1:]
            rel_parts = [p for p in rel_str.split("/") if p and p not in (".", "..")]
            target_path = (self.data_dir / Path(*rel_parts)).resolve()
            if not is_within_directory(self.data_dir, target_path):
                self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                return
            if not target_path.is_file():
                self._send_json(
                    {"error": "Asset not found", "path": req_path},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            mime, _ = mimetypes.guess_type(str(target_path))
            if not mime:
                mime = "application/octet-stream"
            is_json = target_path.suffix.lower() == ".json"
            cache_hdr = (
                "no-store, no-cache, must-revalidate"
                if is_json
                else "public, max-age=5"
            )
            self._serve_file(target_path, content_type=mime, cache_control=cache_hdr)
            return

        if req_path == "/favicon.ico":
            self._send_bytes(b"", content_type="image/x-icon", status=HTTPStatus.NO_CONTENT)
            return

        self._send_json({"error": "Not Found", "path": req_path}, status=HTTPStatus.NOT_FOUND)

    def do_GET(self) -> None:  # noqa: N802
        self._handle_get_or_head()

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_get_or_head()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        req_path = posixpath.normpath(unquote(parsed.path))
        if not req_path.startswith("/"):
            req_path = "/" + req_path

        content_len = 0
        try:
            content_len = max(0, int(self.headers.get("Content-Length", "0")))
        except ValueError:
            content_len = 0
        req_body = self.rfile.read(content_len) if content_len > 0 else b""

        if req_path == "/api/live/reset":
            self._proxy_live(
                "/live/reset",
                method="POST",
                query=parsed.query,
                body=req_body,
            )
            return

        self._send_json(
            {"error": "Not Found", "path": req_path},
            status=HTTPStatus.NOT_FOUND,
        )


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve RK3588 E2E 3D perception telemetry web viewer (replay + live)."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8769,
        help="Listen port (default: 8769)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing viewer_trace.json, frames/, and optional before_after.json",
    )
    parser.add_argument(
        "--rk-live-url",
        default="http://192.168.1.131:8770",
        help="Base URL of the RK3588 live camera server (default: http://192.168.1.131:8770)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    ViewerRequestHandler.data_dir = data_dir
    ViewerRequestHandler.rk_live_url = args.rk_live_url.rstrip("/")

    server = ReusableThreadingHTTPServer((args.host, args.port), ViewerRequestHandler)
    print(f"[web_viewer] Serving UI from:     {SCRIPT_DIR}")
    print(f"[web_viewer] Serving replay from: {data_dir}")
    print(f"[web_viewer] RK3588 live proxy:   {ViewerRequestHandler.rk_live_url}")
    print(f"[web_viewer] URL: http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web_viewer] Shutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
