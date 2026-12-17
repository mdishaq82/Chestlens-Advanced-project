"""Serve the prebuilt browser model on loopback with only Python's standard library."""

import argparse
import functools
import http.server
import sys
import threading
import webbrowser
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
    }

    def list_directory(self, path):
        self.send_error(404)
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1] / "frontend/dist"
    if not (root / "research/model.json").exists():
        sys.exit(
            "Missing built dashboard. Extract the full release ZIP, or run npm ci and npm run build from frontend/."
        )
    handler = functools.partial(Handler, directory=str(root))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(
        f"ChestLens is running at {url}. Leave this window open. Press Ctrl+C to stop.",
        flush=True,
    )
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
