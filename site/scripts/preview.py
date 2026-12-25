"""Serve the built site (dist/) over HTTP on this machine and open it.

Double-clicking dist/index.html does not work: the pages use root-relative
paths (/_astro/..., /og/...) and browsers block module scripts, fetch, Web
Workers and WebAssembly under file://, so the search, the theme toggle, the
tabs and the calculator all need a real http:// origin.

Only the standard library is used, so this runs with any Python 3.11+ and
needs no `npm install`. Windows users can double-click preview.cmd instead.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DIST = Path(__file__).resolve().parent.parent / "dist"

# Explicit types for what the site serves. Python's default table asks the
# Windows registry, which on some machines maps .js to text/plain and makes
# the browser refuse every module script.
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".wasm": "application/wasm",
    ".whl": "application/octet-stream",
    ".inv": "application/octet-stream",
}


class SiteHandler(SimpleHTTPRequestHandler):
    """Static files with the site's MIME types, its 404 page, and a quiet log."""

    def guess_type(self, path: str) -> str:
        return CONTENT_TYPES.get(Path(path).suffix.lower(), "application/octet-stream")

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        page = DIST / "404.html"
        if code == 404 and page.is_file():
            body = page.read_bytes()
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
            return
        super().send_error(code, message, explain)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Log only what went wrong; a preview does not need one line per asset."""
        if str(code)[:1] in "45":
            super().log_request(code, size)


def free_port(preferred: int) -> int:
    for port in (preferred, *range(preferred + 1, preferred + 20)):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise SystemExit(f"no free port between {preferred} and {preferred + 19}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # One above the dev server's 5144 (astro.config.mjs) so both can run at once.
    parser.add_argument("--port", type=int, default=5145)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = parser.parse_args()

    if not (DIST / "index.html").is_file():
        print(f"{DIST} has no index.html. Run `npm run build` in {DIST.parent} first.")
        return 1

    port = free_port(args.port)
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(SiteHandler, directory=str(DIST)))
    url = f"http://localhost:{port}/"
    print(f"Serving {DIST}\n  {url}\nPress Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
