"""NeuroWalk server — serves the simulation and persists champion brains.

Usage:  python server.py [port]
Then open http://localhost:8000

Endpoints:
  POST /api/save            body: {fitness, generation, genes: [...]}
  GET  /api/leaderboard     -> [{name, fitness, generation, saved_at}, ...]
  GET  /api/brains          -> list of saved brain names
  GET  /api/load?name=x     -> full brain JSON
"""

import json
import re
import sys
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent
BRAINS = ROOT / "brains"
BRAINS.mkdir(exist_ok=True)
LEADERBOARD = BRAINS / "leaderboard.json"


def read_leaderboard():
    if LEADERBOARD.exists():
        try:
            return json.loads(LEADERBOARD.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def write_leaderboard(board):
    board.sort(key=lambda e: -e["fitness"])
    LEADERBOARD.write_text(json.dumps(board[:50], indent=2), encoding="utf-8")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):  # keep the console quiet
        # args aren't always strings (log_error passes an HTTPStatus), so
        # render the message before inspecting it
        msg = fmt % args if args else fmt
        if "/api/" in msg:
            super().log_message(fmt, *args)

    def end_headers(self):
        # dev server: never let the browser cache stale JS modules — a cached
        # main.js silently runs old logic after every code change
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, obj, status=200):
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/leaderboard":
            return self.send_json(read_leaderboard())
        if parsed.path == "/api/brains":
            names = sorted(p.stem for p in BRAINS.glob("*.json") if p.name != "leaderboard.json")
            return self.send_json(names)
        if parsed.path == "/api/load":
            name = parse_qs(parsed.query).get("name", [""])[0]
            name = re.sub(r"[^A-Za-z0-9_\-]", "", name)
            path = BRAINS / f"{name}.json"
            if not name or not path.exists():
                return self.send_json({"error": "brain not found"}, 404)
            return self.send_json(json.loads(path.read_text(encoding="utf-8")))
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self.send_json({"error": "unknown endpoint"}, 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))
            genes = data["genes"]
            fitness = float(data["fitness"])
            generation = int(data.get("generation", 0))
            if not isinstance(genes, list) or not genes:
                raise ValueError("genes must be a non-empty list")
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return self.send_json({"error": f"bad payload: {exc}"}, 400)

        name = f"champ_gen{generation}_{int(time.time())}"
        brain = {
            "name": name,
            "fitness": fitness,
            "generation": generation,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "genes": genes,
        }
        (BRAINS / f"{name}.json").write_text(json.dumps(brain), encoding="utf-8")

        board = read_leaderboard()
        board.append({k: brain[k] for k in ("name", "fitness", "generation", "saved_at")})
        write_leaderboard(board)
        print(f"  saved champion {name}  fitness={fitness:.1f}")
        return self.send_json({"ok": True, "name": name})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print("=" * 52)
    print("  NEUROWALK — embodied AI evolution gym")
    print(f"  running at {url}")
    print("  champions persist in ./brains/  ·  Ctrl+C stops")
    print("=" * 52)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")


if __name__ == "__main__":
    main()
