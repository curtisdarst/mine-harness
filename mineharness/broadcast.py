"""Broadcast layer.

Turns a run into something watchable. The harness pushes state snapshots into a
Broadcaster, a standard-library HTTP server exposes them, and the dashboard
polls. OBS points a browser source at it.

Two modes matter.

  live     the model plays while you record
  replay   read a saved JSONL log and re-serve it at a controlled pace

Replay is the one you will actually use for finished videos. Local model
latency is uneven, so a live run has dead air of four seconds here and eleven
seconds there. Record once, then replay at a fixed pace and re-record the
screen. You get the same real decisions with watchable rhythm, and you can
re-cut the visuals without paying for inference again.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import Board
from .solver import Solution

DASHBOARD = Path(__file__).parent / "dashboard.html"


class Broadcaster:
    """Thread-safe store of the current state of every panel."""

    def __init__(self, title: str = "", log_path: str | None = None):
        self.lock = threading.Lock()
        self.panels: dict[str, dict] = {}
        self.order: list[str] = []
        self.title = title
        self.started = time.time()
        self.tick = 0
        # Bumped only by real state changes. The client renders off this, so a
        # poll that finds nothing new costs nothing and does not repaint.
        self.version = 0
        self.log = open(log_path, "w", encoding="utf-8") if log_path else None

    # ------------------------------------------------------------- writing

    def register(self, panel_id: str, model: str, tier: int, seed: int) -> None:
        with self.lock:
            if panel_id not in self.panels:
                self.order.append(panel_id)
            self.version += 1
            self.panels[panel_id] = {
                "id": panel_id,
                "model": model,
                "tier": tier,
                "seed": seed,
                "board": [],
                "width": 0,
                "height": 0,
                "safe": [],
                "mines": [],
                "highlight": None,
                "feed": [],
                "ribbon": [],
                "stats": {},
                "status": "waiting",
                "move_n": 0,
            }

    def push_board(
        self,
        panel_id: str,
        board: Board,
        solution: Solution | None = None,
        highlight: tuple[int, int] | None = None,
    ) -> None:
        grid = [
            [board.cell_char(x, y) for x in range(board.width)]
            for y in range(board.height)
        ]
        with self.lock:
            p = self.panels[panel_id]
            p["board"] = grid
            p["width"] = board.width
            p["height"] = board.height
            p["safe"] = [list(c) for c in (solution.safe if solution else [])]
            p["mines"] = [list(c) for c in (solution.mines if solution else [])]
            p["highlight"] = list(highlight) if highlight else None
            p["mines_remaining"] = board.mines_remaining()
            p["hidden"] = len(board.hidden_cells())
            p["status"] = board.status
            self.version += 1

    def push_feed(self, panel_id: str, kind: str, text: str, meta: dict | None = None) -> None:
        """kind is one of think, tool, action, verdict, error."""
        with self.lock:
            p = self.panels[panel_id]
            p["feed"].append(
                {"kind": kind, "text": text[:600], "meta": meta or {}, "t": round(time.time() - self.started, 2)}
            )
            p["feed"] = p["feed"][-14:]
            self.version += 1

    def push_move(self, panel_id: str, record) -> None:
        with self.lock:
            p = self.panels[panel_id]
            p["ribbon"].append(record.classification)
            p["move_n"] = record.n
            self.version += 1
        # Written outside the lock, and driven by the move rather than by the
        # poll loop, so every move lands in the log exactly once.
        self.snapshot()

    def push_stats(self, panel_id: str, stats: dict) -> None:
        with self.lock:
            self.panels[panel_id]["stats"] = stats
            self.version += 1

    def finish(self, panel_id: str, result: str, summary: dict) -> None:
        with self.lock:
            p = self.panels[panel_id]
            p["status"] = result
            p["stats"] = summary
            self.version += 1

    # ------------------------------------------------------------- reading

    def snapshot(self) -> dict:
        with self.lock:
            self.tick += 1
            snap = {
                "title": self.title,
                "tick": self.tick,
                "version": self.version,
                "elapsed": round(time.time() - self.started, 1),
                "panels": [json.loads(json.dumps(self.panels[k])) for k in self.order],
            }
        if self.log:
            self.log.write(json.dumps(snap) + "\n")
            self.log.flush()
        return snap

    def close(self) -> None:
        if self.log:
            self.log.close()
            self.log = None


class MoveBarrier:
    """Holds every racer at the same move number.

    A plain threading.Barrier deadlocks the moment one game ends while the
    others are still playing, so this one lets a finished runner leave and
    releases anybody already waiting on it.
    """

    def __init__(self, parties: int):
        self.parties = parties
        self.count = 0
        self.gen = 0
        self.cv = threading.Condition()

    def wait(self, timeout: float | None = 300.0) -> None:
        with self.cv:
            if self.parties <= 1:
                return
            gen = self.gen
            self.count += 1
            if self.count >= self.parties:
                self.count = 0
                self.gen += 1
                self.cv.notify_all()
            else:
                self.cv.wait_for(lambda: self.gen != gen, timeout=timeout)

    def leave(self) -> None:
        with self.cv:
            self.parties -= 1
            if self.parties > 0 and self.count >= self.parties:
                self.count = 0
                self.gen += 1
            self.cv.notify_all()


def merge_logs(paths: list[str], out_path: str) -> int:
    """Align separately recorded runs by move number into one synced replay.

    This is how the four-way comparison actually gets made. Each run is
    recorded on its own with the whole GPU to itself, which keeps its tokens
    per second honest, and then the logs are stacked so move 7 in every panel
    lands on the same frame. A run that finishes early holds its final frame
    while the others keep playing, so a dead panel sits there reading LOST
    next to one still working, which is the shot.
    """
    runs = []
    for path in paths:
        by_move: dict[int, dict] = {}
        title = ""
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                frame = json.loads(line)
                title = frame.get("title", title)
                for panel in frame.get("panels", []):
                    # Last frame seen at each move count is the settled board.
                    by_move[len(panel.get("ribbon", []))] = panel
        if by_move:
            runs.append({"frames": by_move, "max": max(by_move), "title": title})

    if not runs:
        raise ValueError("no usable frames found in those logs")

    longest = max(r["max"] for r in runs)
    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for move in range(longest + 1):
            panels = []
            for r in runs:
                available = [m for m in r["frames"] if m <= move]
                key = max(available) if available else min(r["frames"])
                panels.append(r["frames"][key])
            if not panels:
                continue
            out.write(json.dumps({
                "title": f"synced · move {move} of {longest}",
                "tick": move,
                "elapsed": move,
                "panels": panels,
            }) + "\n")
            written += 1
    return written


class ReplayBroadcaster:
    """Serves a saved log at a controlled pace."""

    def __init__(self, path: str, speed: float = 1.0, hold: float = 0.6):
        self.frames = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.frames.append(json.loads(line))
        # De-duplicate consecutive identical frames so the pace is one frame
        # per actual change rather than one per poll.
        deduped = []
        last = None
        for fr in self.frames:
            key = json.dumps([p["board"] for p in fr["panels"]] + [p["ribbon"] for p in fr["panels"]] + [p["feed"] for p in fr["panels"]])
            if key != last:
                deduped.append(fr)
                last = key
        self.frames = deduped
        self.speed = speed
        self.hold = hold
        self.i = 0
        self.next_at = time.time() + hold / speed

    def snapshot(self) -> dict:
        now = time.time()
        if now >= self.next_at and self.i < len(self.frames) - 1:
            self.i += 1
            self.next_at = now + self.hold / self.speed
        frame = dict(self.frames[self.i])
        frame["version"] = self.i
        frame["replay"] = {"frame": self.i + 1, "total": len(self.frames)}
        return frame

    def close(self) -> None:
        pass


def serve(broadcaster, port: int = 8765, open_browser: bool = False) -> ThreadingHTTPServer:
    html = DASHBOARD.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal clean for capture
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/state"):
                body = json.dumps(broadcaster.snapshot()).encode()
                self._send(200, body, "application/json")
            elif self.path in ("/", "/index.html"):
                self._send(200, DASHBOARD.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    if open_browser:
        import webbrowser

        webbrowser.open(f"http://127.0.0.1:{port}/")
    return server
