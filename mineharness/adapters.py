"""Board backends.

The solver, tiers, verifier, dashboard, and ribbon never learn which backend
they are running against. They only need a board that can answer the read API
below, so adding a real application meant writing an adapter rather than
rewriting the project.

  StaticBoard   a frozen snapshot, used by the verifier to grade a move
                against the position it was played from
  WebBoard      a real Minesweeper page in a real browser, driven with real
                mouse clicks, read through the DOM

Reading through the DOM instead of matching pixels is a deliberate choice. Tile
matching is what you use when you cannot get at the application's state, and it
introduces a failure mode where a misread 3 gets recorded as a model mistake.
Since the clone is self-hosted, the exact state is available, and perception
error stays out of the measurement.

The mine layout is generated in Python and injected before the first click, so
seed 42 is the same board in the browser as it is in the engine.
"""

from __future__ import annotations

from .engine import FLAGGED, HIDDEN, LOST, PLAYING, REVEALED, WON, generate_mines

Cell = tuple[int, int]


class StaticBoard:
    """An immutable board snapshot that satisfies the read API."""

    def __init__(
        self,
        width: int,
        height: int,
        n_mines: int,
        state: dict[Cell, str],
        numbers: dict[Cell, int],
        known_mines: set[Cell],
        status: str = PLAYING,
        seed: int | None = None,
    ):
        self.width = width
        self.height = height
        self.n_mines = n_mines
        self.state = dict(state)
        self.numbers = dict(numbers)
        self.mines = set(known_mines)
        self.status = status
        self.seed = seed

    # ------------------------------------------------------------- geometry

    def all_cells(self):
        for y in range(self.height):
            for x in range(self.width):
                yield (x, y)

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def neighbors(self, x: int, y: int):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if self.in_bounds(nx, ny):
                    yield (nx, ny)

    def adjacent_mines(self, x: int, y: int) -> int:
        return self.numbers.get((x, y), 0)

    # ---------------------------------------------------------------- views

    def flags_used(self) -> int:
        return sum(1 for c in self.all_cells() if self.state[c] == FLAGGED)

    def mines_remaining(self) -> int:
        return self.n_mines - self.flags_used()

    def hidden_cells(self) -> list[Cell]:
        return [c for c in self.all_cells() if self.state[c] == HIDDEN]

    def revealed_cells(self) -> list[Cell]:
        return [c for c in self.all_cells() if self.state[c] == REVEALED]

    def cell_char(self, x: int, y: int) -> str:
        s = self.state[(x, y)]
        if s == FLAGGED:
            return "F"
        if s == HIDDEN:
            return "."
        if (x, y) in self.mines:
            return "*"
        n = self.numbers.get((x, y), 0)
        return "_" if n == 0 else str(n)

    def to_text(self) -> str:
        head = "    " + " ".join(f"{x:>2}" for x in range(self.width))
        rows = [head]
        for y in range(self.height):
            cells = " ".join(f"{self.cell_char(x, y):>2}" for x in range(self.width))
            rows.append(f"{y:>3} {cells}")
        return "\n".join(rows) + (
            "\nLegend: . = hidden, F = flagged, _ = 0 adjacent mines, "
            "1-8 = adjacent mine count\n"
            f"Mines remaining (total minus flags): {self.mines_remaining()}"
        )

    def snapshot(self) -> "StaticBoard":
        return StaticBoard(
            self.width, self.height, self.n_mines, self.state,
            self.numbers, self.mines, self.status, self.seed,
        )

    clone_public = snapshot


class WebBoard(StaticBoard):
    """A real Minesweeper page driven with real mouse clicks.

    Requires playwright. Install with:

        pip install playwright
        playwright install chromium
    """

    def __init__(
        self,
        width: int = 9,
        height: int = 9,
        n_mines: int = 10,
        seed: int | None = None,
        headless: bool = False,
        url: str | None = None,
        click_delay: float = 0.35,
        slow_pointer: bool = True,
        scale: float = 1.0,
    ):
        super().__init__(width, height, n_mines, {}, {}, set(), PLAYING, seed)
        self.headless = headless
        self.click_delay = click_delay
        self.slow_pointer = slow_pointer
        self.scale = scale
        self.placed = False
        self.exploded_on: Cell | None = None
        self._pw = None
        self._browser = None
        self.page = None
        self._url = url
        self._server = None

    # ------------------------------------------------------------- lifecycle

    def start(self) -> "WebBoard":
        from playwright.sync_api import sync_playwright

        url = self._url
        if url is None:
            self._server, url = serve_clone()
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=self.headless,
            args=["--force-device-scale-factor=2"] if not self.headless else [],
        )
        self.page = self._browser.new_page(
            viewport={"width": 760, "height": 720},
            device_scale_factor=2,
        )
        self.page.goto(
            f"{url}?w={self.width}&h={self.height}"
            f"&m={self.n_mines}&scale={self.scale}"
        )
        self.page.wait_for_selector(".c")
        self._sync()
        return self

    def close(self) -> None:
        for closer in (
            lambda: self._browser and self._browser.close(),
            lambda: self._pw and self._pw.stop(),
            lambda: self._server and self._server.shutdown(),
        ):
            try:
                closer()
            except Exception:
                pass

    # ----------------------------------------------------------------- read

    def _sync(self) -> None:
        st = self.page.evaluate("() => window.MS.state()")
        self.width, self.height = st["w"], st["h"]
        self.n_mines = st["total"]
        self.state, self.numbers, self.mines = {}, {}, set()
        for c in st["cells"]:
            key = (c["x"], c["y"])
            self.state[key] = c["s"]
            if c["n"] is not None:
                self.numbers[key] = c["n"]
            if c["mine"]:
                self.mines.add(key)
        self.status = {"playing": PLAYING, "won": WON, "lost": LOST}[st["status"]]
        if st["boom"]:
            bx, by = st["boom"].split(",")
            self.exploded_on = (int(bx), int(by))

    # ---------------------------------------------------------------- moves

    def _place_if_needed(self, first_click: Cell) -> None:
        """Inject the Python-generated layout before the first reveal lands."""
        if self.placed:
            return
        mines = generate_mines(
            self.width, self.height, self.n_mines, self.seed, first_click
        )
        self.page.evaluate(
            "list => window.MS.setMines(list)", [[x, y] for (x, y) in sorted(mines)]
        )
        self.placed = True

    def _click(self, x: int, y: int, button: str = "left") -> None:
        el = self.page.query_selector(f'.c[data-x="{x}"][data-y="{y}"]')
        if el is None:
            raise RuntimeError(f"no cell element at ({x},{y})")
        box = el.bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        if self.slow_pointer:
            # Visible pointer travel. On camera the cursor crossing the board
            # is what sells that something is driving a real application.
            self.page.mouse.move(cx, cy, steps=18)
            self.page.wait_for_timeout(int(self.click_delay * 1000))
        self.page.mouse.click(cx, cy, button=button)
        self.page.wait_for_timeout(120)

    def reveal(self, x: int, y: int) -> dict:
        if self.status != PLAYING:
            return {"ok": False, "error": f"game already {self.status}"}
        if not self.in_bounds(x, y):
            return {"ok": False, "error": f"({x},{y}) is off the board"}
        if self.state[(x, y)] == REVEALED:
            return {"ok": False, "error": f"({x},{y}) is already revealed"}
        if self.state[(x, y)] == FLAGGED:
            return {"ok": False, "error": f"({x},{y}) is flagged, unflag first"}

        self._place_if_needed((x, y))
        before = set(self.revealed_cells())
        self._click(x, y, "left")
        self._sync()
        opened = [c for c in self.revealed_cells() if c not in before]
        return {
            "ok": True,
            "hit_mine": self.status == LOST and self.exploded_on == (x, y),
            "revealed": opened,
        }

    def flag(self, x: int, y: int) -> dict:
        if self.status != PLAYING:
            return {"ok": False, "error": f"game already {self.status}"}
        if not self.in_bounds(x, y):
            return {"ok": False, "error": f"({x},{y}) is off the board"}
        if self.state[(x, y)] == REVEALED:
            return {"ok": False, "error": f"({x},{y}) is revealed, cannot flag"}
        if self.state[(x, y)] == FLAGGED:
            return {"ok": False, "error": f"({x},{y}) is already flagged"}
        self._click(x, y, "right")
        self._sync()
        return {"ok": True}


def serve_clone(port: int = 0):
    """Serve the bundled clone. Returns the server and its URL."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path

    page = Path(__file__).parent / "minesweeper_web" / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    actual = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{actual}/"


def make_board(
    backend: str,
    width: int,
    height: int,
    n_mines: int,
    seed: int,
    headless: bool = False,
    **kwargs,
):
    """Build either backend. Both honour the same seed and produce the same board."""
    if backend == "engine":
        from .engine import Board

        return Board(width, height, n_mines, seed)
    if backend == "web":
        return WebBoard(
            width, height, n_mines, seed, headless=headless, **kwargs
        ).start()
    raise ValueError(f"unknown backend '{backend}', expected 'engine' or 'web'")
