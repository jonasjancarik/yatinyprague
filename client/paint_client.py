# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.7",
#   "diffusers>=0.37",
#   "transformers",
#   "accelerate",
#   "peft",
#   "safetensors",
#   "pillow",
#   "requests",
#   "huggingface_hub>=2.4",
#   "rich>=13",
#   "numpy",
#   "shapely",
# ]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32' and platform_machine == 'AMD64'" }]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Yet Another Tiny Prague painting client: paints map frames for the shared Prague map.

    uv run https://<coordinator>/paint_client.py --name "Your name"

It asks the coordinator for a frame, repaints the 3D render as an illustration on your
GPU (Apple Silicon or NVIDIA), uploads the painting, and repeats until you stop
it with Ctrl+C. The first start downloads about 7.5 GB of model weights. In a terminal it
shows a live status line and a summary every 10 frames; piped into a log, it writes plain lines.
One painter runs per computer; from another window, --status says what it's doing and --stop
stops it once the current frame is done. Its log is in ~/.cache/yatinyprague/painter.log.

The first run signs you up under --name (or a random name) and keeps your key in
~/.config/yatinyprague/keys.json, so later runs need no options. To paint under
the same name on several computers, --show-key prints your key to pass as --token (or
YATINYPRAGUE_TOKEN) on the others. --rename "New name"
changes your name later; your frames and place on the leaderboard stay yours.
Once, it also offers occasional email updates (press Enter to skip, or pass
--newsletter you@example.com).

With Blender, it also makes the 3D renders that frames are painted from, whenever there's nothing to
paint. Without Blender 4.2 or newer installed, it downloads the project's own copy from blender.org
(about 400 MB, checked against its published checksum, kept in ~/.cache/yatinyprague/blender), asking
first in a terminal; "no" is remembered, and --blender download changes your mind later.
--render only does nothing but renders (no painting model needed, so any computer can help);
--render never skips them. For renders it downloads parts of the city's 3D
model, about 1 GB each, to /tmp/yatinyprague (--cache-dir), keeps at most --cache-gb of them, and
offers to delete them when it stops; --clean deletes them right away.
--server, --token can also come from YATINYPRAGUE_URL and YATINYPRAGUE_TOKEN.

There's also a GPT version of the map, painted with OpenAI's image model on your own API key
(OPENAI_API_KEY, or asked for once and kept in ~/.config/yatinyprague/openai_key). Your key goes only
to OpenAI, never to the map's server, and a run stops before spending more than --budget US dollars.
The first time in a terminal, the painter asks which map to help with: the main map (--edition flux),
the GPT version (gpt) or both at once (both), and remembers the answer. /paint_gpt.py paints only the
GPT version and leaves out the free model's packages, so it needs no GPU and starts in seconds.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import platform
import signal
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# torch prints a harmless warning about log redirects on macOS when it loads; keep the screen for what matters
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

import requests  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn  # noqa: E402
from rich.errors import MarkupError  # noqa: E402
from rich.text import Text  # noqa: E402
from rich.theme import Theme  # noqa: E402

# Everyone must paint with exactly this setup, or neighbouring frames won't match.
# "+hints": some frames come with their own prompt embeddings, made from the prompt plus a few words
# about a landmark in them (for example a fountain's stone spire the model would otherwise paint as a tree)
EMBEDS_PIPELINE = "flux2-klein-4b-distilled+fastcello-flux2-klein-4b@4e747aa+hints"  # resolution does not change the prompt embeddings
PIPELINE = EMBEDS_PIPELINE + "+2048-fullref"
MODEL = ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294")
MODEL_FILES = ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
               "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors",
               "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]
LORA = ("handful/fastcello-flux2-klein-4b", "4e747aa0b3b0ed7e26eb45d966441050bc9e89db")
TEXT_MODEL = ("black-forest-labs/FLUX.2-klein-base-4B", "a3b4f4849157f664bdbc776fd7453c2783562f4d")
PROMPT = ("Repaint this 3D map render as mgwarm warm pixel-art map, "
          "keeping every road, building and tree in place")
EMBEDS = "prompt_embeds.safetensors"
DEFAULT_SERVER = None  # filled in by the coordinator when it serves this script
# "gpt" (set by the coordinator for /paint_gpt.py): paint the GPT version of the map with OpenAI's image
# model on your own API key, instead of the main map on your own GPU
DEFAULT_EDITION = "flux"
OPENAI_KEY_FILE = Path.home() / ".config" / "yatinyprague" / "openai_key"
OPENAI_EDITS = "https://api.openai.com/v1/images/edits"
KEYS = Path.home() / ".config" / "yatinyprague" / "keys.json"
CACHE = Path.home() / ".cache" / "yatinyprague"
FRAME_PX = 2048  # painting/reference pixels; the geographic grid stays in project.json


# the map's own colours: terracotta roofs, ochre plaster, the green of Petřín (readable on dark and light terminals)
THEME = Theme({"accent": "#d0693f", "ok": "#7da55a", "warn": "#d9963a", "place": "bold",
               "bar.back": "grey35", "bar.complete": "#d0693f", "bar.finished": "#7da55a", "bar.pulse": "#e0a35c",
               "progress.elapsed": "dim", "progress.percentage": "dim"})
CONSOLE = Console(highlight=False, theme=THEME)
SUMMARY_EVERY = 10
LANG = "en"  # "cs" for Czech: from --lang, YATINYPRAGUE_LANG or the computer's language (main sets it)


def tr(en: str, cs: str) -> str:
    """The message in the volunteer's language."""
    return cs if LANG == "cs" else en


def system_lang() -> str:
    """Czech when the computer is set to Czech, else English."""
    if v := os.environ.get("YATINYPRAGUE_LANG"):
        return "cs" if v.lower().startswith("cs") else "en"
    if sys.platform == "darwin":  # a Mac's Terminal often says LANG=en_US even when the Mac itself is in Czech
        try:
            import subprocess
            out = subprocess.run(["defaults", "read", "-g", "AppleLanguages"], capture_output=True, text=True,
                                 timeout=3, check=False).stdout
            first = out.strip("()\n ").split(",")[0].strip().strip('"').lower()
            if first:
                return "cs" if first.startswith("cs") else "en"
        except (OSError, subprocess.SubprocessError):
            pass
    for k in ("LC_ALL", "LC_MESSAGES", "LANG"):
        if v := os.environ.get(k):
            return "cs" if v.lower().startswith("cs") else "en"
    return "en"


# set when an AI coding assistant runs the painter: Claude Code (CLAUDECODE, AI_AGENT), Codex (CODEX_SANDBOX…),
# Gemini CLI (GEMINI_CLI). They may give it a pseudo-terminal, where the live status line would redraw
# into their output several times a second.
ASSISTANT_VARS = ("CLAUDECODE", "AI_AGENT", "CODEX_SANDBOX", "CODEX_SANDBOX_NETWORK_DISABLED", "GEMINI_CLI")


def plain_wanted(flag: bool) -> bool:
    """One plain line per event instead of boxes, colours and a live status line."""
    return flag or bool(os.environ.get("YATINYPRAGUE_PLAIN")) or any(os.environ.get(v) for v in ASSISTANT_VARS)


PLAIN = False  # main sets it from plain_wanted()


def interactive() -> bool:
    """Whether to ask questions: only with a person typing at a terminal, never for an assistant."""
    return sys.stdin.isatty() and not PLAIN


def yes(answer: str, default: bool = False) -> bool:
    """An answer to a [y/N] question, in English or Czech (a, ano)."""
    a = answer.strip().lower()
    return default if not a else a in ("y", "yes", "a", "ano")


def log(msg: str) -> None:
    """A timestamped line; in a terminal it prints above the live status line. It also goes to the
    painter's log file while one is open (see RunControl)."""
    RUN.write_log(msg)
    if CONSOLE.is_terminal:
        CONSOLE.print(f"[dim]{time.strftime('%H:%M')}[/]  {msg}")
    else:  # a log file or an assistant reading the output: the words without the colour codes
        try:
            msg = Text.from_markup(msg).plain
        except MarkupError:
            pass
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def watch_ctrl_c() -> None:
    """Answer Ctrl+C at once, even while the GPU is busy: a GPU call can't be interrupted, so the
    first press says so and stops after it; a second press quits right away. Ctrl+C is received
    by a helper thread, because the main thread may be waiting on the GPU for a while."""
    if not hasattr(signal, "pthread_sigmask"):  # Windows: keep Python's usual Ctrl+C
        return
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:  # started with Ctrl+C switched off (nohup, &)
        return
    import _thread
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})  # threads started from here on inherit this

    def wait():
        signal.sigwait({signal.SIGINT})
        log(tr("Stopping as soon as the current step is done. Press Ctrl+C again to quit right away.",
               "Skončím, jakmile doběhne rozdělaný krok. Dalším Ctrl+C skončím hned."))
        _thread.interrupt_main()
        signal.sigwait({signal.SIGINT})
        log(tr("Quit. Any frame in progress goes back to the pool after a while.",
               "Konec. Rozdělané políčko se za chvíli vrátí ostatním."))
        os._exit(130)

    threading.Thread(target=wait, daemon=True, name="ctrl-c").start()


class RunControl:
    """One painter per computer, which other windows (and AI assistants) can look at and stop.

    While it paints it holds a lock on painter.lock, so a second copy says so instead of sharing the GPU;
    the operating system lets go of the lock even if the painter crashes. painter.json says what it's
    doing (--status). --stop leaves painter.stop, and the painter stops once the frame it's on is done.
    Every line it writes also goes to painter.log."""

    LOG_KEEP = 5 * 2**20  # a bigger log moves to painter.log.1 when the painter starts

    def __init__(self, folder: Path):
        self.folder = folder
        self.lock_path, self.status_path = folder / "painter.lock", folder / "painter.json"
        self.stop_path, self.log_path = folder / "painter.stop", folder / "painter.log"
        self.lock_file = self.log_file = None
        self.write_lock = threading.Lock()
        self.stopping = threading.Event()
        self.sessions: list = []
        self.state: dict = {}
        self.activity: dict[str, str] = {}

    @staticmethod
    def _lock(f) -> bool:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    @staticmethod
    def _unlock(f) -> None:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        f.close()

    def running(self) -> bool:
        """Whether a painter is running on this computer."""
        if self.lock_file:
            return True
        try:
            f = open(self.lock_path, "a+")
        except OSError:
            return False
        if self._lock(f):
            self._unlock(f)
            return False
        f.close()
        return True

    def read_status(self) -> dict:
        try:
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def acquire(self) -> None:
        """Become this computer's painter, or stop with a word about the one already running."""
        self.folder.mkdir(parents=True, exist_ok=True)
        f = open(self.lock_path, "a+")
        if not self._lock(f):
            f.close()
            pid = self.read_status().get("pid")
            sys.exit(tr(f"The painter is already running on this computer{f' (process {pid})' if pid else ''}. "
                        "--status shows what it's doing, and --stop stops it once the current frame is done.",
                        f"Na tomto počítači už malování běží{f' (proces {pid})' if pid else ''}. "
                        "--status ukáže, co dělá, a --stop ho zastaví, jakmile dokončí rozdělané políčko."))
        self.lock_file = f
        self.stop_path.unlink(missing_ok=True)  # a request left from an earlier run mustn't stop this one
        try:
            if self.log_path.stat().st_size > self.LOG_KEEP:
                os.replace(self.log_path, self.log_path.with_name("painter.log.1"))
        except OSError:
            pass
        try:
            self.log_file = open(self.log_path, "a", encoding="utf-8", buffering=1)
        except OSError:
            self.log_file = None
        self.write_log(f"--- painter started, process {os.getpid()}")
        self.state = {"pid": os.getpid(), "started": time.time(), "log": str(self.log_path)}
        self.write_status(tr("starting", "spouštím se"))
        import atexit
        atexit.register(self.release)

    def release(self) -> None:
        if not self.lock_file:
            return
        self.state["ended"] = time.time()
        self.write_status(tr("stopped", "zastaveno"))
        self.stop_path.unlink(missing_ok=True)
        f, self.lock_file = self.lock_file, None
        self._unlock(f)
        if self.log_file:
            self.write_log(f"--- painter stopped, process {os.getpid()}")
            self.log_file.close()
            self.log_file = None

    def write_log(self, msg: str) -> None:
        if not self.log_file:
            return
        try:
            msg = Text.from_markup(msg).plain
        except MarkupError:
            pass
        with self.write_lock:
            try:
                self.log_file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
            except (OSError, ValueError):
                pass

    def write_status(self, activity: str | None = None, key: str = "main") -> None:
        """Save what the painter is doing now (activity, for the main map or the GPT version) and how
        much it has done, for --status."""
        if not self.lock_file:
            return
        with self.write_lock:
            if activity is not None:
                self.activity[key] = activity
            data = {**self.state, "updated": time.time(), "doing": list(self.activity.values()),
                    "painted": sum(x.done for x in self.sessions),
                    "rendered": sum(x.rendered for x in self.sessions)}
            tmp = self.status_path.with_name("painter.json.tmp")
            try:
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(tmp, self.status_path)
            except OSError:  # Windows refuses while --status happens to be reading it; the next update will do
                pass

    def stop_requested(self) -> bool:
        """True once --stop has asked this painter to stop; checked between frames."""
        if not self.stopping.is_set() and self.lock_file and self.stop_path.exists():
            self.stopping.set()
            log(tr("Stopping, as asked with --stop.", "Končím, jak bylo požádáno přes --stop."))
            self.write_status(tr("stopping", "končím"))
        return self.stopping.is_set()

    def request_stop(self) -> None:
        """--stop: ask the running painter to stop once the frame it's on is done."""
        if not self.running():
            print(tr("The painter isn't running on this computer.", "Malování na tomto počítači neběží."))
            return
        self.stop_path.write_text(str(time.time()))
        pid = self.read_status().get("pid")
        print(tr(f"Asked the painter{f' (process {pid})' if pid else ''} to stop. It finishes the frame it's on "
                 "first, which can take a few minutes; --status shows when it has stopped.",
                 f"Požádal jsem malování{f' (proces {pid})' if pid else ''}, ať skončí. Nejdřív dokončí rozdělané "
                 "políčko, což může trvat pár minut; --status ukáže, až skončí."))

    def show_status(self) -> None:
        """--status: what the painter on this computer is doing, or how its last run ended."""
        st, now = self.read_status(), time.time()
        when = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
        painted, rendered = st.get("painted", 0), st.get("rendered", 0)
        done = tr(f"{num(painted)} {'frame' if painted == 1 else 'frames'} painted, "
                  f"{num(rendered)} 3D {'render' if rendered == 1 else 'renders'} made",
                  f"namalováno {num(painted)} {plural(painted, 'políčko', 'políčka', 'políček')}, "
                  f"hotovo {num(rendered)} {plural(rendered, '3D render', '3D rendery', '3D renderů')}")
        if not self.running():
            print(tr("The painter isn't running on this computer.", "Malování na tomto počítači neběží."))
            if st.get("started"):
                ended = st.get("ended") or st.get("updated") or st["started"]
                print(tr(f"Its last run: {when(st['started'])} to {when(ended)}, {done}.",
                         f"Poslední spuštění: {when(st['started'])} až {when(ended)}, {done}."))
            if st.get("log"):
                print(tr(f"Log: {st['log']}", f"Log: {st['log']}"))
            return
        if not st.get("started"):
            print(tr("The painter is running on this computer, but hasn't said what it's doing yet.",
                     "Malování na tomto počítači běží, ale zatím neřeklo, co dělá."))
            return
        print(tr(f"The painter is running (process {st.get('pid')}) since {when(st['started'])}, "
                 f"for {duration(now - st['started'])}: {done}.",
                 f"Malování běží (proces {st.get('pid')}) od {when(st['started'])}, "
                 f"už {duration(now - st['started'])}: {done}."))
        for doing in st.get("doing") or []:
            print(tr(f"Now: {doing}", f"Teď: {doing}"))
        if self.stop_path.exists():
            print(tr("It will stop once the current frame is done.", "Skončí, jakmile dokončí rozdělané políčko."))
        print(tr(f"Last update {duration(now - st.get('updated', now))} ago. Log: {st.get('log')}",
                 f"Poslední zpráva před {duration(now - st.get('updated', now))}. Log: {st.get('log')}"))


RUN = RunControl(CACHE)


def num(n: float) -> str:
    return f"{n:,.0f}".replace(",", "\u00a0") if LANG == "cs" else f"{n:,.0f}"


def dec(x: float, places: int = 1) -> str:
    """A decimal number, with a decimal comma in Czech."""
    s = f"{x:.{places}f}"
    return s.replace(".", ",") if LANG == "cs" else s


def ordinal(n: int) -> str:
    if LANG == "cs":
        return f"{n}."
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def plural(n: int, one: str, few: str, many: str) -> str:
    """Czech plural: 1 políčko, 2–4 políčka, 5 políček (English callers pass the same word twice)."""
    return one if n == 1 else few if 2 <= n <= 4 else many


def duration(secs: float) -> str:
    secs = int(secs)
    if secs < 90:
        return f"{secs} s"
    if secs < 5400:
        return f"{round(secs / 60)} min"
    return f"{secs // 3600} h {secs % 3600 // 60:02d} min"


class Places:
    """Says where a frame is in words, e.g. "1.2 km north-east of Old Town Square, looking south",
    from the views' cameras the coordinator publishes. Falls back to the frame's id."""
    COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
    # "0,7 km jihozápadně od …", "pohled na sever"
    SMER = ("severně", "severovýchodně", "východně", "jihovýchodně", "jižně", "jihozápadně", "západně", "severozápadně")
    POHLED = ("na sever", "na severovýchod", "na východ", "na jihovýchod", "na jih", "na jihozápad", "na západ",
              "na severozápad")
    # the centre's name in Czech, after "od" and "u" (genitive)
    NAMES_CS = (("Old Town Square", "Staroměstského náměstí"),)

    def __init__(self, srv: "Server"):
        try:
            r = srv.request("GET", "/api/views", tries=2)
            self.info = r.json() if r.status_code == 200 else None
        except ValueError:
            self.info = None

    def describe(self, frame_id: str) -> str:
        try:
            view, rest = frame_id.split("_f", 1)
            i, j = (int(x) for x in rest.split("_"))
            c = self.info
            heading = next(v["heading_deg"] for v in c["views"] if v["id"] == view)
        except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
            return frame_id
        h, e = math.radians(heading), math.radians(c["elevation_deg"])
        step = c["step_px"] / c["px_per_m"]
        u, v = i * step, -j * step
        s = v / math.sin(e)  # the frame's middle on the ground, at the anchor's height
        east = u * math.cos(h) + s * math.sin(h)
        north = -u * math.sin(h) + s * math.cos(h)
        grid_north = c.get("grid_north_deg", 0)  # headings are in the Czech grid, turned from true north
        look = round((heading - grid_north) / 90) % 4 * 2
        cx, cy = c.get("centre", {}).get("xy", (0, 0))
        name = c.get("centre", {}).get("name", "the centre")
        dx, dy = east - cx, north - cy
        km = math.hypot(dx, dy) / 1000
        bearing = round(((math.degrees(math.atan2(dx, dy)) - grid_north) % 360) / 45) % 8
        if LANG == "cs":
            jmeno = dict(self.NAMES_CS).get(name, "centra")
            where = f"u {jmeno}" if km < 0.35 else f"{dec(km)} km {self.SMER[bearing]} od {jmeno}"
            return f"{where}, pohled {self.POHLED[look]}"
        where = f"at {name}" if km < 0.35 else f"{km:.1f} km {self.COMPASS[bearing]} of {name}"
        return f"{where}, looking {self.COMPASS[look]}"


class Server:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.s = requests.Session()
        self.s.headers["authorization"] = f"Bearer {token}"

    def request(self, method: str, path: str, tries: int = 6, **kw) -> requests.Response:
        for k in range(tries):
            try:
                r = self.s.request(method, self.url + path, timeout=120, **kw)
                if r.status_code < 500:
                    return r
                log(tr(f"server error {r.status_code}, retrying", f"chyba serveru {r.status_code}, zkouším znovu"))
            except requests.RequestException as e:
                log(tr(f"can't reach the server ({e.__class__.__name__}), retrying",
                       f"server je nedostupný ({e.__class__.__name__}), zkouším znovu"))
            time.sleep(min(300, 5 * 2 ** k))
        sys.exit(tr("Giving up: the server isn't answering.", "Vzdávám to: server neodpovídá."))


def load_keys() -> dict:
    try:
        return json.loads(KEYS.read_text())
    except (OSError, ValueError):
        return {}


def ask(prompt: str) -> str:
    """input() that treats a closed input (Ctrl+D, or nothing attached) as an empty answer."""
    try:
        return input(prompt).strip()
    except EOFError:
        print()
        return ""


def save_keys(keys: dict) -> None:
    KEYS.parent.mkdir(parents=True, exist_ok=True)
    KEYS.write_text(json.dumps(keys, indent=1))
    KEYS.chmod(0o600)


def save_key(server: str, name: str, token: str) -> None:
    keys = load_keys()
    keys[server] = {**keys.get(server, {}), "name": name, "token": token}
    save_keys(keys)


def get_token(server: str, a) -> str:
    """The token to paint with: given, saved from an earlier run, or a new sign-up."""
    if a.token:
        return a.token
    saved = load_keys().get(server)
    if saved and saved.get("token") and not a.forget_key:
        if a.name and a.name != saved["name"]:
            log(tr(f"this computer already paints as {saved['name']}; ignoring --name "
                   f'(to change the name, use --rename "{a.name}")',
                   f"tento počítač už maluje jako {saved['name']}; --name přeskakuji "
                   f'(jméno změníte pomocí --rename "{a.name}")'))
        return saved["token"]
    asking = a.name is None and interactive()
    if asking:
        print(tr("\nWelcome to Yet Another Tiny Prague! Your name appears on the map's leaderboard next to the frames you paint.",
                 "\nVítejte v projektu Yet Another Tiny Prague! Vaše jméno se objeví v žebříčku u políček, která namalujete."))
    name = a.name
    while True:
        if asking:
            name = ask(tr("Pick a name (or press Enter for a random one): ", "Zvolte si jméno (nebo Enter pro náhodné): "))
        r = Server(server, "").request("POST", "/api/register", json={"name": name or ""})
        if r.status_code == 200:
            break
        problem = r.json().get("error", r.status_code)
        if not asking or r.status_code == 429:
            sys.exit(tr(f"Couldn't sign you up: {problem}", f"Registrace se nepovedla: {problem}"))
        print(problem)
    d = r.json()
    save_key(server, d["name"], d["token"])
    log(tr(f"signed up as {d['name']}; your key is saved in {KEYS}",
           f"zaregistrováno jako {d['name']}; váš klíč je uložen v {KEYS}"))
    log(tr("to paint under the same name on another computer, start the painter here once with --show-key",
           "chcete-li malovat pod stejným jménem na jiném počítači, spusťte tu malování jednou s --show-key"))
    return d["token"]


def show_key(server: str) -> None:
    """Print the saved key for painting under the same name on another computer: only when asked for,
    so it never ends up in an ordinary log someone shares."""
    token = (load_keys().get(server) or {}).get("token")
    if not token:
        sys.exit(tr(f"This computer has no saved key for {server} yet. Start the painter once to sign up.",
                    f"Tento počítač zatím nemá uložený klíč pro {server}. Spusťte malování jednou a zaregistrujte se."))
    print(tr(f"Your key: {token}\n\nOn the other computer, set the environment variable YATINYPRAGUE_TOKEN to this key "
             "before starting the painter, or pass --token with it. Keep it to yourself: anyone with the key paints "
             "under your name.",
             f"Váš klíč: {token}\n\nNa druhém počítači nastavte před spuštěním malování proměnnou prostředí "
             "YATINYPRAGUE_TOKEN na tento klíč, nebo ho předejte přes --token. Nikomu ho nedávejte: kdo ho má, "
             "maluje pod vaším jménem."))


def offer_newsletter(srv: Server, server: str, email: str | None) -> None:
    """Sign up for email updates with --newsletter, or ask once per server when run from a terminal."""
    keys = load_keys()
    if not email and (keys.get(server, {}).get("news_asked") or not interactive()):
        return
    r = srv.request("GET", "/api/newsletter", tries=2)
    if r.status_code != 200 or not r.json().get("enabled"):
        if email:
            log(tr("email updates aren't available yet; skipping --newsletter",
                   "e-mailové novinky zatím nejsou k dispozici; --newsletter přeskakuji"))
        return
    if not email:
        print(tr("\nWould you like an occasional email about how the map is going? A few a year; "
                 "you can unsubscribe from any of them.",
                 "\nChcete občas e-mail o tom, jak mapa roste? Pár ročně; "
                 "z každého se můžete odhlásit."))
        email = ask(tr("Your email (or press Enter to skip): ", "Váš e-mail (nebo Enter pro přeskočení): "))
        keys.setdefault(server, {})["news_asked"] = True
        save_keys(keys)
    if not email:
        return
    r = srv.request("POST", "/api/newsletter", json={"email": email, "lang": LANG})
    d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    log(d.get("message") if r.status_code == 200 else tr(f"couldn't sign up for email updates: {d.get('error', r.status_code)}",
                                                         f"přihlášení k novinkám se nepovedlo: {d.get('error', r.status_code)}"))


def rename(srv: Server, server: str, name: str) -> None:
    r = srv.request("POST", "/api/me/name", json={"name": name, "lang": LANG})
    d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code == 404:
        sys.exit(tr("This server can't change names yet.", "Tento server zatím neumí měnit jména."))
    if r.status_code != 200:
        sys.exit(tr(f"Couldn't change your name: {d.get('error', r.status_code)}",
                    f"Jméno se nepodařilo změnit: {d.get('error', r.status_code)}"))
    keys = load_keys()
    if server in keys:
        keys[server]["name"] = d["name"]
        save_keys(keys)
    log(d["message"])


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        try:
            import subprocess
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            chip = ""
        return "mps", f"{chip} Mac" if chip.startswith("Apple") else platform.machine() + " Mac"
    if torch.cuda.is_available():
        # Detect incompatible drivers/kernels before downloading any model weights.
        try:
            probe = torch.ones(1, device="cuda") + 1
            torch.cuda.synchronize()
            del probe
        except (RuntimeError, AssertionError) as e:
            sys.exit(tr(f"CUDA could not run a small test: {e}. Update the NVIDIA driver and use a CUDA-enabled PyTorch build.",
                        f"CUDA nezvládla krátký test: {e}. Aktualizujte ovladač NVIDIA a použijte PyTorch s podporou CUDA."))
        return "cuda", torch.cuda.get_device_name(0)
    sys.exit(tr("No supported GPU found. This needs an Apple Silicon Mac or an NVIDIA GPU; "
                "a CPU would take hours per frame. This computer can still make the 3D renders frames are painted "
                "from (start again with --render only), or paint the GPT version with OpenAI (--edition gpt).",
                "Nenašel jsem podporovanou grafiku. Je potřeba Mac s čipem Apple Silicon nebo grafická karta NVIDIA; "
                "na procesoru by jedno políčko trvalo hodiny. Tento počítač ale může dělat 3D rendery, ze kterých "
                "se maluje (spusťte znovu s --render only), nebo malovat verzi GPT přes OpenAI (--edition gpt)."))


def model_downloaded() -> bool:
    from huggingface_hub import snapshot_download
    try:
        # An existing snapshot directory can still be an interrupted download.
        model = Path(snapshot_download(MODEL[0], revision=MODEL[1], local_files_only=True))
        lora = Path(snapshot_download(LORA[0], revision=LORA[1], local_files_only=True))
        return (all((model / name).is_file() for name in MODEL_FILES)
                and (lora / "pytorch_lora_weights.safetensors").is_file())
    except Exception:  # anything missing means the first start's download is still to come
        return False


class ModelDownloadProgress:
    """Periodic plain lines from Hub's byte counters, including Xet network transfers.

    Network bytes and reconstructed file bytes differ with compression/deduplication;
    report both, rather than pretending the number of finished files is a percentage.
    """

    def __init__(self, label: str, interval: float = 20):
        from tqdm.auto import tqdm

        self.label, self.interval = label, interval
        self.started = self.last_data = time.monotonic()
        self.previous_time, self.previous_bytes = self.started, 0
        self.bars = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        owner = self

        class PlainTqdm(tqdm):
            def __init__(self, *args, **kwargs):
                # Keep byte counters working even without a terminal or when HF bars
                # are globally disabled. display() suppresses all terminal control codes.
                kwargs["disable"] = False
                kwargs["file"] = io.StringIO()  # tqdm.close() also writes a newline
                super().__init__(*args, **kwargs)
                if self.unit == "B":
                    with owner.lock:
                        owner.bars.append(self)

            def display(self, *args, **kwargs):
                pass

            def update(self, n=1):
                result = super().update(n)
                if n and self.unit == "B" and self.desc == "Downloading bytes":
                    with owner.lock:
                        owner.last_data = time.monotonic()
                return result

        self.tqdm_class = PlainTqdm

    def report(self) -> None:
        now = time.monotonic()
        with self.lock:
            transfer = sum(b.n for b in self.bars if b.desc in ("Downloading bytes", "Download complete"))
            files = [b for b in self.bars if b.desc not in ("Downloading bytes", "Download complete")]
            completed = sum(b.n for b in files)
            total = sum(b.total or 0 for b in files)
            last_data = self.last_data
        speed = max(0, transfer - self.previous_bytes) / max(0.001, now - self.previous_time)
        self.previous_time, self.previous_bytes = now, transfer
        size = f"{dec(completed / 2**30, 2)}/{dec(total / 2**30, 2)} GB"
        files_status = tr(f"files {size}", f"soubory {size}") if total else tr("finding file sizes", "zjišťuji velikosti souborů")
        log(tr(f"Downloading {self.label}: received {dec(transfer / 2**30, 2)} GB; {files_status}; "
               f"{dec(speed / 2**20)} MB/s; elapsed {duration(now - self.started)}; last data {duration(now - last_data)} ago",
               f"Stahuji {self.label}: přijato {dec(transfer / 2**30, 2)} GB; {files_status}; "
               f"{dec(speed / 2**20)} MB/s; uplynulo {duration(now - self.started)}; poslední data před {duration(now - last_data)}"))

    def __enter__(self):
        self.report()

        def watch():
            while not self.stop.wait(self.interval):
                self.report()

        self.thread = threading.Thread(target=watch, daemon=True, name="model-download-progress")
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        self.report()
        if exc_type is None:
            log(tr(f"Download of {self.label} complete.", f"Staženo: {self.label}."))


def download_model(repo: tuple[str, str], patterns: list[str] | None, label: str, quiet: bool = False) -> None:
    from huggingface_hub import snapshot_download

    options = dict(revision=repo[1], allow_patterns=patterns)
    if PLAIN or not CONSOLE.is_terminal:
        with ModelDownloadProgress(label) as progress:
            snapshot_download(repo[0], **options, tqdm_class=progress.tqdm_class)
    else:
        # Keep the Hub's live byte bars in an interactive terminal.
        from tqdm.auto import tqdm

        class QuietTqdm(tqdm):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **{**kwargs, "disable": True})

        snapshot_download(repo[0], **options, **({"tqdm_class": QuietTqdm} if quiet else {}))


def configure_reference_resolution(pipe):
    """Lift Diffusers' 1-Mpx reference cap on this instance, matching the 2048 output.

    The model weights, scheduler, prompt and LoRA stay unchanged. Retain an area
    limit for oversized input rather than changing the library globally.
    """
    resize = pipe.image_processor._resize_to_target_area

    def resize_reference(image, target_area):
        if image.width * image.height <= FRAME_PX * FRAME_PX:
            return image
        return resize(image, FRAME_PX * FRAME_PX)

    pipe.image_processor._resize_to_target_area = resize_reference
    return pipe


def load_pipeline(device: str):
    import torch
    from diffusers import Flux2KleinPipeline

    def load():
        pipe = Flux2KleinPipeline.from_pretrained(MODEL[0], revision=MODEL[1], text_encoder=None, tokenizer=None,
                                                  dtype=torch.bfloat16, local_files_only=True)
        pipe.load_lora_weights(LORA[0], revision=LORA[1], weight_name="pytorch_lora_weights.safetensors",
                               local_files_only=True)
        configure_reference_resolution(pipe)
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    if not model_downloaded():
        log(tr("Downloading the painting model, about 7.5 GB. This happens only on the first start.",
               "Stahuji malovací model, asi 7,5 GB. To se děje jen při prvním spuštění."))
        download_model(MODEL, MODEL_FILES, tr("painting model", "malovací model"))
        download_model(LORA, ["pytorch_lora_weights.safetensors"], tr("illustration style", "ilustrační styl"))
    if not CONSOLE.is_terminal:
        log(tr("loading the painting model…", "načítám malovací model…"))
        return load()
    with CONSOLE.status(tr("Loading the painting model…", "Načítám malovací model…"), spinner="dots",
                        spinner_style="accent"):
        return load()


def prompt_with(hint: str | None) -> str:
    """The prompt for a frame: the plain one, or with a landmark hint added (admin.py hint)."""
    return f"{PROMPT}. {hint}" if hint else PROMPT


# The parts of TEXT_MODEL that turn a prompt into embeddings: about 7.5 GB, fetched only by clients that
# make corrections (and only once corrections are waiting), never its image model.
ENCODER_FILES = ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*"]
CORRECTION_MIN_RAM = 15.5 * 2**30   # a "16 GB" machine, with the painting model unloaded meanwhile
CORRECTION_MIN_VRAM = 10 * 2**30    # an NVIDIA card has to hold the encoder by itself
CORRECTION_MIN_DISK = 10 * 2**30


def encoder_downloaded() -> bool:
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(TEXT_MODEL[0], revision=TEXT_MODEL[1], local_files_only=True, allow_patterns=ENCODER_FILES)
        return True
    except Exception:  # anything missing means it isn't (fully) downloaded yet
        return False


def download_encoder(quiet: bool = False) -> None:
    download_model(TEXT_MODEL, ENCODER_FILES, tr("correction model", "model pro opravy"), quiet=quiet)


def can_correct(device: str) -> str | None:
    """Why this computer can't make corrections, or None when it can."""
    import shutil

    from huggingface_hub import constants
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else 0
    if ram and ram < CORRECTION_MIN_RAM:
        return tr(f"it needs a computer with 16 GB of memory or more (this one has {gb(ram)})",
                  f"potřebuje počítač s alespoň 16 GB paměti (tento má {gb(ram)})")
    if device == "cuda":
        import torch
        vram = torch.cuda.get_device_properties(0).total_memory
        if vram < CORRECTION_MIN_VRAM:
            return tr(f"it needs a graphics card with 10 GB of memory or more (this one has {gb(vram)})",
                      f"potřebuje grafickou kartu s alespoň 10 GB paměti (tato má {gb(vram)})")
    cache = Path(constants.HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < CORRECTION_MIN_DISK and not encoder_downloaded():
        return tr(f"it needs about 10 GB of free disk space for the text model, in {cache}",
                  f"textový model potřebuje asi 10 GB volného místa v {cache}")
    return None


def encode_prompts(prompts: list[str], device: str):
    """Prompt embeddings, made with the 7.5 GB text encoder: for corrections, and for the organiser."""
    import gc

    import torch
    from diffusers import Flux2KleinPipeline
    download_encoder()  # nothing to do once it's there
    enc = Flux2KleinPipeline.from_pretrained(TEXT_MODEL[0], revision=TEXT_MODEL[1], transformer=None, vae=None,
                                             dtype=torch.bfloat16, local_files_only=True)
    enc.text_encoder.to(device)
    with torch.no_grad():
        out = [enc.encode_prompt(p, device=device)[0].cpu().contiguous() for p in prompts]
    del enc
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return out


def embeds_bytes(pe, prompt: str) -> bytes:
    from safetensors.torch import save
    return save({"prompt_embeds": pe.contiguous()}, metadata={"prompt": prompt, "pipeline": EMBEDS_PIPELINE})


def embeds_pipeline(path: Path) -> str | None:
    """The painting setup a prompt embeddings file was made for (its "pipeline" note)."""
    from safetensors import safe_open
    with safe_open(str(path), "np") as f:
        return (f.metadata() or {}).get("pipeline")


def plain_embeds(srv) -> Path:
    """The plain prompt's embeddings: downloaded once, and again whenever the painting setup changes
    (a new LoRA comes with a new prompt), so a kept copy from an older setup is never used."""
    path = CACHE / EMBEDS
    if path.exists() and embeds_pipeline(path) in (EMBEDS_PIPELINE, PIPELINE):
        return path
    r = srv.request("GET", f"/api/asset/{EMBEDS}")
    r.raise_for_status()
    part = path.with_suffix(".part")
    part.write_bytes(r.content)
    if embeds_pipeline(part) not in (EMBEDS_PIPELINE, PIPELINE):
        part.unlink()
        raise SystemExit(tr("The server's prompt embeddings are for a different painting setup than this client. "
                            "Please try again later, or tell the organiser.",
                            "Zadání na serveru patří k jinému nastavení malování, než má tento program. "
                            "Zkuste to prosím později, nebo dejte vědět organizátorovi."))
    part.replace(path)
    return path


def export_prompt_embeds(out: str, hint: str | None = None) -> None:
    """Admin only: encode the prompt (with a landmark hint, if given) once, for the clients to download."""
    from safetensors.torch import save_file
    device, _ = pick_device()
    prompt = prompt_with(hint)
    pe = encode_prompts([prompt], device)[0]
    save_file({"prompt_embeds": pe}, out, metadata={"prompt": prompt, "pipeline": EMBEDS_PIPELINE})
    print(f"wrote {out} {tuple(pe.shape)}")


def preview_hint(render_path: str, out: str, hint: str) -> None:
    """Admin only: paint one frame here with the plain prompt and with a landmark hint, side by side, to
    see what the hint does before any painter gets it. A hint for a landmark the render doesn't show
    makes the model invent one, often much too large."""
    import torch
    from PIL import Image
    device, _ = pick_device()
    plain, hinted = encode_prompts([PROMPT, prompt_with(hint)], device)
    pipe = load_pipeline(device)
    render = Image.open(render_path).convert("RGB").resize((FRAME_PX, FRAME_PX), Image.LANCZOS)
    pics = [pipe(image=render, prompt_embeds=pe.to(device), width=FRAME_PX, height=FRAME_PX, num_inference_steps=4,
                 guidance_scale=1.0, generator=torch.Generator("cpu").manual_seed(0)).images[0] for pe in (plain, hinted)]
    sheet = Image.new("RGB", (FRAME_PX * 3, FRAME_PX))
    for k, im in enumerate([render, *pics]):
        sheet.paste(im, (k * FRAME_PX, 0))
    sheet.save(out, quality=90)
    print(f"wrote {out}: the render, the plain painting, the painting with the hint")


# ------------------------------------------------------------------ 3D renders
# Every frame is painted from a 3D render of the city, made with Blender from the city's 3D model
# (IPR Praha's mesh sheets). Clients with Blender make those renders too, exactly like the
# project's pipeline/render_batch.py, when there's nothing to paint (or always, with --render only).

BLENDER_MIN = (4, 2)
TEXTURE_PX = 2048  # pipeline/prepare_sheet.py: textures shrunk to this keep Blender's memory use low
BLENDER_PAGE = "https://www.blender.org/download/"
# Without Blender installed, the client can download this one from blender.org into CACHE. Everyone
# who does renders with the same version, the one the project's own renders were made with.
PORTABLE_BLENDER = "5.2.4"
PORTABLE_BUILDS = {  # (platform, machine) -> (file, SHA-256 from blender.org's blender-5.2.4.sha256, size in MB)
    ("darwin", "arm64"): ("blender-5.2.4-macos-arm64.dmg",
                          "e73d564f97061b2496ccc5a0bd738937d2d3d0acae23621a00bbc7534dfd135f", 346),
    ("linux", "x86_64"): ("blender-5.2.4-linux-x64.tar.xz",
                          "2fd14c50987426897ba60237ee996edf2b4151f4b1a72a460ca20be58c1d2d86", 385),
    ("win32", "amd64"): ("blender-5.2.4-windows-x64.zip",
                         "bbd78f8931dc940444da4ff2983374930f9f5c092ae0e330588e9760bb9d967c", 406),
    ("win32", "arm64"): ("blender-5.2.4-windows-arm64.zip",
                         "7e5227cbea71e06dd19b1b564640768d4517b097a3115d800c92eccaae39a992", 274),
}
PORTABLE_URL = "https://download.blender.org/release/Blender5.2/"


def default_cache_dir() -> Path:
    import tempfile
    return Path("/tmp/yatinyprague") if os.name == "posix" else Path(tempfile.gettempdir()) / "yatinyprague"


def folder_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def gb(n_bytes: float) -> str:
    return f"{dec(n_bytes / 2**30)} GB"


def portable_build() -> tuple[str, str, int] | None:
    import platform as pf
    return PORTABLE_BUILDS.get((sys.platform, pf.machine().lower()))


def portable_dir() -> Path:
    return CACHE / "blender" / PORTABLE_BLENDER


def portable_exe() -> Path | None:
    """The downloaded Blender's executable, once it has been completely unpacked."""
    d = portable_dir()
    if not (d / "ready").exists():
        return None
    for exe in (d / "Blender.app/Contents/MacOS/Blender", *d.glob("blender-*/blender"), *d.glob("blender-*/blender.exe")):
        if exe.exists():
            return exe
    return None


def download_blender() -> Path:
    """Download Blender from blender.org, check it against the pinned SHA-256, and unpack it into CACHE."""
    import hashlib
    import shutil
    import subprocess
    import tarfile
    import tempfile
    import zipfile
    name, sha, mb = portable_build()
    d = portable_dir()
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    archive = d / name
    log(tr(f"Downloading Blender {PORTABLE_BLENDER} from blender.org ({mb} MB) to {d}",
           f"Stahuji Blender {PORTABLE_BLENDER} z blender.org ({mb} MB) do {d}"))
    digest = hashlib.sha256()
    with requests.get(PORTABLE_URL + name, stream=True, timeout=60) as r, open(archive, "wb") as f:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or mb * 2**20)
        with Progress(SpinnerColumn(style="accent"), TextColumn("{task.description}"), BarColumn(bar_width=28),
                      TextColumn("{task.percentage:>3.0f} %", style="dim"), TimeElapsedColumn(), console=CONSOLE,
                      transient=True, disable=not CONSOLE.is_terminal) as bar:
            task = bar.add_task(tr(f"Downloading Blender {PORTABLE_BLENDER}", f"Stahuji Blender {PORTABLE_BLENDER}"),
                                total=total)
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                bar.advance(task, len(chunk))
    if digest.hexdigest() != sha:
        archive.unlink()
        raise RuntimeError(tr("the downloaded Blender didn't match its published checksum",
                              "stažený Blender nesouhlasí se zveřejněným kontrolním součtem"))
    log(tr("Unpacking Blender", "Rozbaluji Blender"))
    if name.endswith(".dmg"):
        with tempfile.TemporaryDirectory() as mnt:
            subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", mnt, str(archive)],
                           check=True, capture_output=True)
            try:
                subprocess.run(["ditto", f"{mnt}/Blender.app", str(d / "Blender.app")], check=True, capture_output=True)
            finally:
                subprocess.run(["hdiutil", "detach", mnt, "-quiet"], capture_output=True)
    elif name.endswith(".tar.xz"):
        with tarfile.open(archive) as t:
            t.extractall(d, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    else:
        with zipfile.ZipFile(archive) as z:
            z.extractall(d)
    archive.unlink()
    (d / "ready").write_text(PORTABLE_BLENDER)
    exe = portable_exe()
    if not exe:
        raise RuntimeError(tr("Blender's program wasn't where it should be after unpacking",
                              "po rozbalení chybí program Blenderu tam, kde má být"))
    return exe


def offer_blender(render: str) -> tuple[str, str] | None:
    """Without Blender installed: download one, asking first in a terminal. A "no" is remembered."""
    build = portable_build()
    if not build:
        return None
    keys = load_keys()
    if interactive():
        if keys.get("blender_declined") and render != "only":
            return None
        answer = ask(tr(f"Blender isn't installed. The painter can download its own copy (Blender {PORTABLE_BLENDER}, "
                        f"{build[2]} MB, from blender.org) to make the 3D renders that frames are painted from, whenever "
                        "there's nothing to paint. Download it? [Y/n] ",
                        f"Blender není nainstalovaný. Program si může stáhnout vlastní (Blender {PORTABLE_BLENDER}, "
                        f"{build[2]} MB, z blender.org) a dělat 3D rendery, ze kterých se maluje, kdykoli není co "
                        "malovat. Stáhnout? [A/n] "))
        if not yes(answer, default=True):
            if render != "only":
                save_keys({**keys, "blender_declined": True})
                log(tr("OK. To make renders later, install Blender or start once with --blender download.",
                       "Dobře. Pro rendery později nainstalujte Blender, nebo jednou spusťte s --blender download."))
            return None
    try:
        exe = download_blender()
    except (OSError, RuntimeError, requests.RequestException, __import__("subprocess").CalledProcessError) as e:
        log(tr(f"[warn]![/] Couldn't set up Blender: {e}. Carrying on without 3D renders.",
               f"[warn]![/] Blender se nepodařilo připravit: {e}. Pokračuji bez 3D renderů."))
        return None
    return find_blender(str(exe))


def find_blender(given: str | None) -> tuple[str, str] | None:
    """Blender's path and version, or None when it isn't installed (or too old)."""
    import glob
    import shutil
    import subprocess
    candidates = [given] if given else [
        os.environ.get("BLENDER"), shutil.which("blender"), "/Applications/Blender.app/Contents/MacOS/Blender",
        *sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe"), reverse=True),
        str(portable_exe() or "")]
    for c in candidates:
        if not c or not Path(c).exists():
            continue
        try:
            out = subprocess.run([c, "--version"], capture_output=True, text=True, timeout=120).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        words = out.splitlines()[0].split() if out else []
        if len(words) >= 2 and words[0] == "Blender":
            version = words[1]
            try:
                if tuple(int(x) for x in version.split(".")[:2]) >= BLENDER_MIN:
                    return c, version
            except ValueError:
                pass
            if given:
                need = '.'.join(map(str, BLENDER_MIN))
                sys.exit(tr(f"--blender {given} is Blender {version}; rendering needs {need} or newer",
                            f"--blender {given} je Blender {version}; rendery potřebují {need} nebo novější"))
    if given:
        sys.exit(tr(f"--blender {given} doesn't look like Blender", f"--blender {given} nevypadá jako Blender"))
    return None


class Renderer:
    """Render jobs: download the 3D model sheets a group of frames needs, render them with Blender, upload."""

    def __init__(self, srv: Server, views: dict | None, blender: tuple[str, str], cache_dir: Path, cache_gb: float):
        self.srv, self.views = srv, views
        self.blender, self.blender_version = blender
        self.dir, self.cap = cache_dir, cache_gb * 2**30
        self.sheets_dir, self.downloads = cache_dir / "sheets", cache_dir / "downloads"
        self.script: Path | None = None
        self.job: str | None = None
        self.progress = None

    def ready(self) -> str | None:
        """Why this server can't hand out render jobs to this client, or None if it can."""
        need = ("frame_px", "render_px", "z_range", "anchor", "views")
        if not self.views or any(k not in self.views for k in need):
            return tr("this server doesn't hand out render jobs yet", "tento server zatím nerozdává rendery")
        return None

    # ---------------------------------------------------------------- the cache
    def prepared(self) -> list[str]:
        if not self.sheets_dir.exists():
            return []
        return sorted(p.name for p in self.sheets_dir.iterdir() if (p / "tiles.json").exists())

    def make_room(self, keep: set[str], need: float) -> None:
        """Delete the least recently used sheets (not needed now) until `need` more bytes fit under the limit."""
        used = folder_bytes(self.dir)
        old = sorted((p for p in self.sheets_dir.glob("*") if p.name not in keep and (p / "tiles.json").exists()),
                     key=lambda p: (p / "tiles.json").stat().st_mtime) if self.sheets_dir.exists() else []
        import shutil
        while old and used + need > self.cap:
            p = old.pop(0)
            size = folder_bytes(p)
            shutil.rmtree(p, ignore_errors=True)
            used -= size
        if used + need > self.cap:
            over = gb(used + need - self.cap)
            log(tr(f"[warn]![/] This job needs about {gb(need)} more; that goes over --cache-gb by {over}",
                   f"[warn]![/] Tahle práce potřebuje asi o {gb(need)} víc; to přesáhne --cache-gb o {over}"))

    def clean(self) -> int:
        import shutil
        n = folder_bytes(self.dir)
        shutil.rmtree(self.dir, ignore_errors=True)
        return n

    # ---------------------------------------------------------------- sheets
    def zip_ok(self, path: Path, sheet: dict) -> bool:
        import zipfile
        mb = path.stat().st_size / 2**20
        if abs(mb - sheet["size_mb"]) > max(5, 0.02 * sheet["size_mb"]):
            return False
        try:
            with zipfile.ZipFile(path) as z:
                z.namelist()
            return True
        except zipfile.BadZipFile:
            return False

    def fetch(self, session: requests.Session, url: str, part: Path, task, label: str) -> None:
        """Download to `part`, resuming what an earlier run left there."""
        have = part.stat().st_size if part.exists() else 0
        r = session.get(url, stream=True, timeout=60, headers={"range": f"bytes={have}-"} if have else {})
        if r.status_code == 416:  # nothing left to download
            return
        if r.status_code not in (200, 206):
            raise RuntimeError(tr(f"answered {r.status_code}", f"odpověď {r.status_code}"))
        if r.status_code == 200:
            have = 0
        total = have + int(r.headers.get("content-length") or 0)
        self.progress.update(task, total=total or None, completed=have)
        of = tr(" of ", " z ") + num(total / 2**20) if total else ""
        with open(part, "ab" if have else "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                have += len(chunk)
                self.progress.update(task, completed=have, stage=f"{num(have / 2**20)}{of} MB {label}")

    def download(self, sheet: dict, task) -> Path:
        self.downloads.mkdir(parents=True, exist_ok=True)
        out = self.downloads / sheet["file"]
        part = out.with_suffix(".zip.part")
        sources = []
        if sheet.get("mirror_url"):
            sources.append((tr("from the project's mirror", "ze zrcadla projektu"), self.srv.url + sheet["mirror_url"], self.srv.s))
        # IPR gets a session of its own, so the painting key never goes to another server
        sources.append((tr("from IPR Praha", "z IPR Praha"), sheet["ipr_url"], requests.Session()))
        for label, url, session in sources:
            for attempt in range(3):
                self.progress.update(task, stage=label)
                try:
                    self.fetch(session, url, part, task, label)
                except (requests.RequestException, RuntimeError) as e:
                    if attempt == 2:
                        log(tr(f"[warn]![/] Couldn't download sheet {sheet['name']} {label} ({e})",
                               f"[warn]![/] List {sheet['name']} se nepodařilo stáhnout {label} ({e})"))
                    time.sleep(10 * (attempt + 1))
                    continue
                part.rename(out)
                if self.zip_ok(out, sheet):
                    return out
                out.unlink()  # incomplete or wrong: start this source again from scratch
        raise RuntimeError(tr(f"couldn't download sheet {sheet['name']}", f"list {sheet['name']} se nepodařilo stáhnout"))

    def unpack(self, zip_path: Path, name: str, task) -> None:
        """Like pipeline/prepare_sheet.py: shrink the textures and note each tile's ground outline."""
        import re
        import shutil
        import zipfile
        import numpy as np
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        tmp = self.sheets_dir / f"{name}.part"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        tiles = {}
        with zipfile.ZipFile(zip_path) as z:
            infos = [i for i in z.infolist() if Path(i.filename).name]
            self.progress.update(task, total=len(infos), completed=0, stage=tr("unpacking", "rozbaluji"))
            for info in infos:
                fn = Path(info.filename).name
                data = z.read(info)
                if fn.endswith(".jpg"):
                    im = Image.open(io.BytesIO(data))
                    im.thumbnail((TEXTURE_PX, TEXTURE_PX), Image.LANCZOS)
                    im.save(tmp / fn, quality=90)
                else:
                    (tmp / fn).write_bytes(data)
                    if fn.endswith(".obj"):
                        xyz = np.array(re.findall(rb"^v (\S+) (\S+) (\S+)", data, flags=re.M), dtype=float)
                        tiles[fn] = dict(min=xyz.min(0).tolist(), max=xyz.max(0).tolist())
                self.progress.advance(task)
        (tmp / "tiles.json").write_text(json.dumps(tiles, indent=1))
        final = self.sheets_dir / name
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
        zip_path.unlink()

    # ---------------------------------------------------------------- cameras
    def camera(self, view: str) -> dict:
        c = self.views
        heading = next(v["heading_deg"] for v in c["views"] if v["id"] == view)
        return dict(heading=heading, elevation=c["elevation_deg"], anchor=c["anchor"],
                    frame_m=c["frame_px"] / c["px_per_m"], step_m=c["step_px"] / c["px_per_m"],
                    render_px=c["render_px"], frame_px=c["frame_px"], z_range=c["z_range"])

    @staticmethod
    def footprint(cam: dict, i: int, j: int) -> list[tuple[float, float]]:
        """Ground points that can appear in frame (i, j) at any height in z_range (pipeline/camera.py)."""
        h, e = math.radians(cam["heading"]), math.radians(cam["elevation"])
        cu, cv, half = i * cam["step_m"], -j * cam["step_m"], cam["frame_m"] / 2
        ax, ay, az = cam["anchor"]
        pts = []
        for z in cam["z_range"]:
            for u, v in ((cu - half, cv - half), (cu + half, cv - half), (cu + half, cv + half), (cu - half, cv + half)):
                s = (v - math.cos(e) * (z - az)) / math.sin(e)
                pts.append((ax + u * math.cos(h) + s * math.sin(h), ay - u * math.sin(h) + s * math.cos(h)))
        return pts

    def tiles_for(self, points, sheet_names) -> list[str]:
        from shapely.geometry import MultiPoint, box
        area = MultiPoint(points).convex_hull
        objs = []
        for name in sheet_names:
            d = self.sheets_dir / name
            for fn, t in json.loads((d / "tiles.json").read_text()).items():
                if box(t["min"][0], t["min"][1], t["max"][0], t["max"][1]).intersects(area):
                    objs.append(str(d / fn))
        return objs

    # ---------------------------------------------------------------- jobs
    def claim(self) -> dict | None:
        r = self.srv.request("POST", "/api/render/claim", json={"have": self.prepared(), "blender": self.blender_version})
        if r.status_code == 204 or r.status_code == 404:
            return None
        if r.status_code != 200:
            log(tr(f"[warn]![/] The server didn't hand out a render job: {r.json().get('error', r.status_code)}",
                   f"[warn]![/] Server nepřidělil render: {r.json().get('error', r.status_code)}"))
            return None
        return r.json()

    def release(self) -> None:
        if self.job:
            try:
                self.srv.request("POST", f"/api/render/{self.job}/done", tries=1)
            except SystemExit:
                pass
            self.job = None

    def fetch_script(self) -> None:
        """Download the Blender script for each job, so a painter left running picks up a changed camera."""
        r = self.srv.request("GET", "/api/asset/blender_render.py")
        r.raise_for_status()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.script = self.dir / "blender_render.py"
        part = self.script.with_suffix(".part")
        part.write_bytes(r.content)
        os.replace(part, self.script)

    def run(self, job: dict, progress, describe, on_done) -> None:
        """Make every render in `job`; on_done(frame, seconds, check) after each upload."""
        import subprocess
        import tempfile
        from collections import defaultdict
        from PIL import Image
        self.job, self.progress = job["job_id"], progress
        stop = threading.Event()

        def keep_claim():
            while not stop.wait(600):
                self.srv.request("POST", f"/api/render/{job['job_id']}/heartbeat", tries=2)

        threading.Thread(target=keep_claim, daemon=True).start()
        try:
            sheets = job["sheets"]
            have = set(self.prepared())
            missing = [s for s in sheets if s["name"] not in have]
            biggest = max((s["size_mb"] for s in missing), default=0) * 2**20
            self.make_room({s["name"] for s in sheets}, sum(s["size_mb"] * 0.75 * 2**20 for s in missing) + biggest)
            for k, s in enumerate(missing, 1):
                count = (tr(f" ({k} of {len(missing)})", f" ({k} z {len(missing)})") if len(missing) > 1 else "")
                what = tr(f"3D model sheet {s['name']}", f"list 3D modelu {s['name']}") + count
                task = progress.add_task(tr(f"Downloading {what}", f"Stahuji {what}"), total=None, stage="")
                try:
                    z = self.download(s, task)
                    progress.update(task, description=tr(f"Unpacking {what}", f"Rozbaluji {what}"))
                    self.unpack(z, s["name"], task)
                finally:
                    progress.remove_task(task)
                log(tr(f"[ok]✓[/] Downloaded {what}", f"[ok]✓[/] Stažen {what}") if CONSOLE.is_terminal
                    else tr(f"downloaded sheet {s['name']}", f"stažen list {s['name']}"))
            for s in sheets:  # recently used: kept longest when the cache is full
                os.utime(self.sheets_dir / s["name"] / "tiles.json")
            self.fetch_script()

            by_view = defaultdict(list)
            for f in job["frames"]:
                by_view[f["view"]].append(f)
            names = [s["name"] for s in sheets]
            for view, frames in by_view.items():
                self.render_view(view, frames, names, progress, describe, on_done, subprocess, tempfile, Image)
        finally:
            stop.set()
            self.release()

    def render_view(self, view, frames, sheet_names, progress, describe, on_done, subprocess, tempfile, Image) -> None:
        cam = self.camera(view)
        points = [p for f in frames for p in self.footprint(cam, f["i"], f["j"])]
        objs = self.tiles_for(points, sheet_names)
        kind = {f["id"]: f["kind"] for f in frames}
        looking = describe(frames[0]["id"]).rsplit(", ", 1)[-1]  # "looking north" / "pohled na sever"
        n = len(frames)
        task = progress.add_task(tr(f"Rendering {n} {'frame' if n == 1 else 'frames'} {looking}",
                                    f"Renderuji {n} {plural(n, 'políčko', 'políčka', 'políček')}, {looking}"),
                                 total=n + 1, stage=tr(f"loading {len(objs)} pieces of the 3D model",
                                                       f"načítám {len(objs)} dílů 3D modelu"))
        with tempfile.TemporaryDirectory() as tmp:
            spec = dict(objs=objs, offset=cam["anchor"][:2], anchor_z=cam["anchor"][2], heading_deg=cam["heading"],
                        elevation_deg=cam["elevation"], frame_m=cam["frame_m"], render_px=cam["render_px"], out_dir=tmp,
                        frames=[dict(id=f["id"], u=f["i"] * cam["step_m"], v=-f["j"] * cam["step_m"]) for f in frames])
            (Path(tmp) / "job.json").write_text(json.dumps(spec))
            proc = subprocess.Popen([self.blender, "-b", "-P", str(self.script), "--", str(Path(tmp) / "job.json")],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            tail, t = [], time.time()
            try:
                for line in proc.stdout:
                    tail = (tail + [line.rstrip()])[-30:]
                    if line.startswith("imported"):
                        progress.update(task, advance=1, stage=tr("rendering", "renderuji"))
                    elif line.startswith("rendered "):
                        fid = line.split()[1]
                        secs, t = time.time() - t, time.time()
                        if self.upload(fid, Path(tmp) / f"{fid}.png", secs, Image, describe):
                            on_done(fid, secs, kind.get(fid) == "check")
                        progress.update(task, advance=1)
                proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                progress.remove_task(task)
            if proc.returncode != 0:
                raise RuntimeError(tr("Blender stopped with an error:\n", "Blender skončil s chybou:\n") + "\n".join(tail[-12:]))

    def upload(self, fid: str, png: Path, secs: float, Image, describe) -> bool:
        im = Image.open(png).convert("RGB")  # full size: the GPT version paints from all of it
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        r = self.srv.request("PUT", f"/api/render/{self.job}/{fid}", data=buf.getvalue(), headers={
            "content-type": "image/jpeg", "x-blender": self.blender_version, "x-seconds": f"{secs:.1f}"})
        if r.status_code != 200:
            log(tr(f"[warn]![/] The render of {describe(fid)} wasn't accepted: {r.json().get('error', r.status_code)}",
                   f"[warn]![/] Render {describe(fid)} nebyl přijat: {r.json().get('error', r.status_code)}"))
        return r.status_code == 200


def gpt_px(p: dict) -> int:
    """The square size, in pixels, the GPT version is painted at (from the server's options)."""
    try:
        return int(str(p["options"]["size"]).split("x")[0])
    except (KeyError, ValueError):
        return FRAME_PX


class OpenAIError(RuntimeError):
    """OpenAI didn't paint this frame; the next one may work."""


class OpenAIPainter:
    """Paints frames for the GPT version of the map with OpenAI's image model, on the painter's own key.
    The model, prompt and options come from the coordinator, so every painter's frames look alike."""

    def __init__(self, key: str, budget: float, srv: Server):
        self.key, self.budget, self.srv = key, budget, srv
        self.spent, self.last_cost = 0.0, None
        self.http = requests.Session()
        self.http.headers["authorization"] = f"Bearer {key}"
        self.styles: dict[str, bytes] = {}

    def can_afford_another(self) -> bool:
        return self.spent + self.next_cost() <= self.budget

    def next_cost(self) -> float:
        # until the first frame says otherwise, assume a frame costs 10 cents (medium quality is about 7)
        return self.last_cost or 0.15

    def style(self, url: str | None) -> bytes | None:
        if url and url not in self.styles:
            r = self.srv.request("GET", url)
            r.raise_for_status()
            self.styles[url] = r.content
        return self.styles.get(url) if url else None

    @staticmethod
    def cost(usage: dict | None, prices: dict) -> float:
        """US dollars for one request, from the token counts OpenAI reports."""
        if not usage:
            return 0.0
        details = usage.get("input_tokens_details") or {}
        image_in = details.get("image_tokens", usage.get("input_tokens", 0) - details.get("text_tokens", 0))
        text_in = details.get("text_tokens", 0)
        return (image_in * prices["image_input"] + text_in * prices["text_input"]
                + usage.get("output_tokens", 0) * prices["image_output"]) / 1e6

    def paint(self, render_jpeg: bytes, p: dict) -> tuple[bytes, float]:
        """The painting (image bytes) and what it cost."""
        files = [("image[]", ("render.jpg", render_jpeg, "image/jpeg"))]
        if style := self.style(p.get("style_url")):
            files.append(("image[]", ("style.webp", style, "image/webp")))
        data = {"model": p["model"], "prompt": p["prompt"], "n": "1", **{k: str(v) for k, v in p["options"].items()}}
        for attempt in range(5):
            try:
                r = self.http.post(OPENAI_EDITS, files=files, data=data, timeout=600)
            except requests.RequestException as e:
                log(tr(f"can't reach OpenAI ({e.__class__.__name__}), retrying",
                       f"OpenAI je nedostupné ({e.__class__.__name__}), zkouším znovu"))
                time.sleep(15 * 2 ** attempt)
                continue
            if r.status_code == 200:
                body = r.json()
                import base64
                cost = self.cost(body.get("usage"), p["prices"])
                self.spent += cost
                self.last_cost = cost
                return base64.b64decode(body["data"][0]["b64_json"]), cost
            try:
                e = r.json().get("error") or {}
            except ValueError:
                e = {}
            msg, code = e.get("message") or r.text[:200], e.get("code") or e.get("type") or ""
            if r.status_code == 401:
                sys.exit(tr(f"OpenAI didn't accept your API key: {msg}\n"
                            f"Set OPENAI_API_KEY, or delete {OPENAI_KEY_FILE} to be asked for it again.",
                            f"OpenAI nepřijalo váš API klíč: {msg}\n"
                            f"Nastavte OPENAI_API_KEY, nebo smažte {OPENAI_KEY_FILE} a program se zeptá znovu."))
            if code in ("insufficient_quota", "billing_hard_limit_reached") or r.status_code == 402:
                sys.exit(tr(f"Your OpenAI account can't pay for more images right now: {msg}",
                            f"Váš účet u OpenAI teď nemá na další obrázky: {msg}"))
            if r.status_code == 403 or code == "model_not_found":
                sys.exit(tr(f"Your OpenAI account can't use {p['model']} yet: {msg}\n"
                            "Image models may need your organisation to be verified at platform.openai.com.",
                            f"Váš účet u OpenAI zatím nemůže používat {p['model']}: {msg}\n"
                            "Obrázkové modely mohou vyžadovat ověření organizace na platform.openai.com."))
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after") or 20 * 2 ** attempt)
                log(tr(f"OpenAI is busy ({r.status_code}), trying again in {wait:.0f} s",
                       f"OpenAI je vytížené ({r.status_code}), zkusím to znovu za {wait:.0f} s"))
                time.sleep(wait)
                continue
            raise OpenAIError(f"{r.status_code} {msg}")
        raise OpenAIError(tr("OpenAI didn't answer after several tries", "OpenAI neodpovědělo ani po několika pokusech"))


def get_openai_key(a) -> str:
    """The painter's OpenAI API key: --openai-key, OPENAI_API_KEY, saved from an earlier run, or asked for."""
    if key := (a.openai_key or os.environ.get("OPENAI_API_KEY", "")).strip():
        return key
    try:
        if key := OPENAI_KEY_FILE.read_text().strip():
            return key
    except OSError:
        pass
    if not interactive():
        sys.exit(tr("Painting the GPT version needs your OpenAI API key: set OPENAI_API_KEY (from "
                    "platform.openai.com/api-keys). It goes only to OpenAI, never to the map's server.",
                    "Malování verze GPT potřebuje váš API klíč od OpenAI: nastavte OPENAI_API_KEY (z "
                    "platform.openai.com/api-keys). Klíč jde jen do OpenAI, nikdy na server mapy."))
    import getpass
    print(tr("\nThe GPT version of the map is painted with OpenAI's image model, on your own OpenAI account.\n"
             "Your key goes only to OpenAI, never to the map's server. Create one at platform.openai.com/api-keys.",
             "\nVerze GPT se maluje obrázkovým modelem OpenAI, na váš vlastní účet u OpenAI.\n"
             "Klíč jde jen do OpenAI, nikdy na server mapy. Vytvoříte ho na platform.openai.com/api-keys."))
    try:
        key = getpass.getpass(tr("OpenAI API key (hidden as you type): ", "API klíč od OpenAI (při psaní není vidět): ")).strip()
    except EOFError:
        key = ""
    if not key:
        sys.exit(tr("No key given.", "Klíč nebyl zadán."))
    if yes(ask(tr(f"Keep it in {OPENAI_KEY_FILE} so you aren't asked again? Only you can read that file. [Y/n] ",
                  f"Uložit ho do {OPENAI_KEY_FILE}, ať se nemusím ptát znovu? Soubor můžete číst jen vy. [A/n] ")),
           default=True):
        OPENAI_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        OPENAI_KEY_FILE.touch(mode=0o600)
        OPENAI_KEY_FILE.chmod(0o600)
        OPENAI_KEY_FILE.write_text(key + "\n")
    return key


# Minimum eligibility checks below predate the 2048 switch; they are not a promise that a frame fits.
# The full-reference 2048 experiment on an RTX 5060 Ti reported about 17 GiB of CUDA allocations,
# beyond its physical 16 GB VRAM. Every upload reports its peak (x-gpu-peak-gb).
PAINT_MIN_RAM = 23.5 * 2**30
PAINT_MIN_VRAM = 11.5 * 2**30
PAINT_SAFE_VRAM = 23.5 * 2**30  # warn below 24 GB; 16 GB completed with allocations beyond physical VRAM
PAINT_MIN_DISK = 10 * 2**30


def paint_shortfall() -> str | None:
    """Why this computer can't paint the main map, or None when it can."""
    try:
        import torch
    except ImportError:  # /paint_gpt.py leaves PyTorch out
        return tr("this copy of the painter only paints the GPT version", "tato verze programu maluje jen verzi GPT")
    if torch.backends.mps.is_available():
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if ram < PAINT_MIN_RAM:
            return tr(f"it needs a Mac with 24 GB of memory or more (this one has {gb(ram)})",
                      f"potřebuje Mac s alespoň 24 GB paměti (tento má {gb(ram)})")
    elif torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory
        if vram < PAINT_MIN_VRAM:
            return tr(f"it needs an NVIDIA graphics card with at least 12 GB of memory; 2048 px painting can exceed 16 GB "
                      f"(this one has {gb(vram)})",
                      f"potřebuje grafickou kartu NVIDIA s alespoň 12 GB paměti; malování ve 2048 px může překročit 16 GB (tato má {gb(vram)})")
    else:
        if sys.platform == "win32":
            if torch.version.cuda is None:
                return tr("this PyTorch installation has no CUDA support. Start the painter with uv run, which selects "
                          "the CUDA build on Windows x64, or install CUDA-enabled PyTorch from pytorch.org",
                          "tato instalace PyTorch nemá podporu CUDA. Spusťte malování přes uv run, které na Windows x64 "
                          "vybere CUDA verzi, nebo nainstalujte PyTorch s podporou CUDA z pytorch.org")
            return tr("PyTorch has CUDA support, but cannot use an NVIDIA GPU. Check the card and update its NVIDIA driver "
                      "(the Windows build uses CUDA 12.8)",
                      "PyTorch má podporu CUDA, ale grafickou kartu NVIDIA nemůže použít. Ověřte kartu a aktualizujte "
                      "její ovladač NVIDIA (verze pro Windows používá CUDA 12.8)")
        return tr("it needs an Apple Silicon Mac or an NVIDIA graphics card",
                  "potřebuje Mac s čipem Apple Silicon nebo grafickou kartu NVIDIA")
    if not model_downloaded():
        import shutil

        from huggingface_hub import constants
        cache = Path(constants.HF_HUB_CACHE)
        cache.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(cache).free < PAINT_MIN_DISK:
            return tr(f"it needs about 10 GB of free disk space for the painting model, in {cache}",
                      f"malovací model potřebuje asi 10 GB volného místa v {cache}")
    return None


def local_gpu() -> bool:
    """Whether this computer can run the free painting model."""
    return paint_shortfall() is None


def gpt_offer(srv: Server) -> tuple[bool, float]:
    """Whether the GPT version is open for painting, and about what a frame costs in US dollars:
    the painters' measured average once 20 frames are on the GPT map, 12 cents before."""
    try:
        o = srv.request("GET", "/api/overview?edition=gpt", tries=2).json()
    except ValueError:
        return False, 0.12
    per = o["usd_per_frame"] if o.get("accepted", 0) >= 20 and o.get("usd_per_frame") else 0.12
    return bool(o.get("open")), per


def ask_edition(srv: Server) -> str:
    """Ask once which map this computer should help with."""
    is_open, per = gpt_offer(srv)
    if not is_open:
        return "flux"
    cents = round(per * 100)
    gpt = tr(f"The GPT version, painted with OpenAI's image model on your own OpenAI account: about {cents} US cents "
             "a frame. Please use only OpenAI credit you'd otherwise leave unused.",
             f"Verze GPT, malovaná obrázkovým modelem OpenAI na váš vlastní účet: asi {cents} amerických centů "
             "za políčko. Použijte prosím jen kredit u OpenAI, který byste jinak nevyužili.")
    if why := paint_shortfall():
        print(tr(f"\nThis computer can't run the free painting model: {why}. It can still help with\n  {gpt}",
                 f"\nTento počítač nezvládne volný malovací model: {why}. Pořád ale může pomoct s\n  {gpt}"))
        return "gpt" if yes(ask(tr("Paint the GPT version? [y/N] ", "Malovat verzi GPT? [a/N] "))) else "flux"
    print(tr("\nWhich map should this computer help \"paint\"?\n"
             "  1  The main map, painted here with a free open image model (the first start downloads about 7.5 GB)\n"
             f"  2  {gpt}\n"
             "  3  Both at once",
             "\nKterou mapu má tento počítač pomáhat „malovat“?\n"
             "  1  Hlavní mapu, malovanou tady volně dostupným obrázkovým modelem (první spuštění stáhne asi 7,5 GB)\n"
             f"  2  {gpt}\n"
             "  3  Obě najednou"))
    return {"2": "gpt", "3": "both"}.get(ask(tr("1, 2 or 3? [1] ", "1, 2, nebo 3? [1] ")), "flux")


def choose_edition(a, srv: Server, server: str) -> str:
    """Which map to paint: --edition, else the answer from an earlier run, else asked once (in a terminal),
    else the main map. The answer is kept, so the same command does the same next time."""
    keys = load_keys()
    if DEFAULT_EDITION == "gpt":  # /paint_gpt.py, without the free model's packages
        if a.edition and a.edition != "gpt":
            sys.exit(tr(f"This copy of the painter only paints the GPT version. For the main map, use "
                        f"uv run {server}/paint_client.py",
                        f"Tato verze programu maluje jen verzi GPT. Pro hlavní mapu použijte "
                        f"uv run {server}/paint_client.py"))
        return "gpt"
    if a.edition:
        choice = a.edition
    elif saved := (keys.get(server) or {}).get("edition"):
        return saved
    elif interactive():
        choice = ask_edition(srv)
    else:
        return "flux"
    keys[server] = {**keys.get(server, {}), "edition": choice}
    save_keys(keys)
    return choice


def paint_alongside(session: "Session", max_frames: int, exit_when_done: bool) -> threading.Thread:
    """Paint the GPT version in the background while this computer paints the main map: the GPT
    version mostly waits for OpenAI, so the two hardly slow each other down."""
    def work():
        try:
            session.run(None, None, max_frames, exit_when_done, None, None, live=False)
        except (Exception, SystemExit) as e:
            log(tr(f"[warn]![/] The GPT version stopped: {e}", f"[warn]![/] Verze GPT se zastavila: {e}"))
    t = threading.Thread(target=work, daemon=True, name="gpt")
    t.start()
    return t


class DemoServer:
    """Stands in for the server in --demo: reads the public views and overview from the real one (so places and
    city numbers are real) and pretends the rest, so nothing is claimed, downloaded or uploaded."""

    class Response:
        def __init__(self, status: int = 200, data=None, content: bytes = b""):
            self.status_code, self._data, self.content, self.headers = status, data, content, {}

        def json(self):
            return self._data

    def __init__(self, url: str, me: dict):
        self.real, self.me, self.frames = Server(url, ""), me, []
        self.render = io.BytesIO()
        from PIL import Image
        Image.new("RGB", (64, 64), (128, 128, 128)).save(self.render, "JPEG")

    def request(self, method: str, path: str, tries: int = 6, **kw):
        if method == "GET" and path.split("?")[0] in ("/api/views", "/api/overview"):
            try:
                return self.real.s.request(method, self.real.url + path, timeout=10)
            except requests.RequestException:
                return self.Response(404)
        if path == "/api/me":
            if len(self.frames) == 2:  # an earlier painting passes the check, as it would during a real run
                self.me = {**self.me, "accepted": self.me["accepted"] + 1}
            return self.Response(data=self.me)
        if path == "/api/claim":
            views = Places(self).info or {}
            ids = [v["id"] for v in views.get("views", [])] or ["h0"]
            n = len(self.frames)
            frame = f"{ids[n * 7 % len(ids)]}_f{3 * n - 2}_{1 - n}"
            self.frames.append(frame)
            return self.Response(data={"frame_id": frame, "lease_id": f"demo{n}", "input_url": "/demo.jpg", "kind": "paint",
                                       "params": {"pipeline": PIPELINE, "steps": 4, "guidance": 1.0, "seed": 0}})
        if path == "/demo.jpg":
            return self.Response(content=self.render.getvalue())
        return self.Response(data={"ok": True})


def demo(a) -> None:
    """--demo: what painting looks like, without a server account, the model or a GPU."""
    from types import SimpleNamespace

    from PIL import Image

    def pipe(image, num_inference_steps, callback_on_step_end, **_):
        for step in range(num_inference_steps):
            time.sleep(a.demo_step)
            callback_on_step_end(None, step, None, {})
        return SimpleNamespace(images=[image])

    no = SimpleNamespace(is_available=lambda: False)
    torch = SimpleNamespace(backends=SimpleNamespace(mps=no), cuda=no, OutOfMemoryError=MemoryError,
                            Generator=lambda _d: SimpleNamespace(manual_seed=lambda _s: None))
    me = {"name": tr("Demo painter", "Ukázkový malíř"), "accepted": 41, "rank": 3, "painters": 12, "rendered": 0}
    srv = DemoServer(a.server, me)
    log(tr("[dim]Demo: nothing is downloaded, painted or uploaded. Place names and the city's numbers are real.[/]",
           "[dim]Ukázka: nic se nestahuje, nemaluje ani neodesílá. Místa a čísla za město jsou skutečná.[/]")
        if CONSOLE.is_terminal else tr("demo: nothing is downloaded, painted or uploaded",
                                       "ukázka: nic se nestahuje, nemaluje ani neodesílá"))
    gpu = tr("a pretend GPU", "předstírané grafice")
    session = Session(srv, a.server, me, gpu, Places(srv))
    session.header()
    log(tr(f"[ok]✓[/] Painting model ready on {gpu} (0 s)", f"[ok]✓[/] Malovací model je připraven na {gpu} (0 s)")
        if CONSOLE.is_terminal else tr(f"ready on {gpu}", f"připraveno na {gpu}"))
    try:
        session.run(pipe, None, a.max_frames or 3, True, torch, Image)
    except KeyboardInterrupt:
        session.stopped()
    else:
        session.summary(final=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paint frames for the Yet Another Tiny Prague map.")
    ap.add_argument("--server", default=os.environ.get("YATINYPRAGUE_URL") or DEFAULT_SERVER)
    ap.add_argument("--name", help="the name shown on the map's leaderboard (first run only; asked for if left out, "
                         "or a random one when not run from a terminal)")
    ap.add_argument("--token", default=os.environ.get("YATINYPRAGUE_TOKEN"), help="an existing key, e.g. from the website")
    ap.add_argument("--newsletter", metavar="EMAIL", help="also sign up for occasional email updates about the map "
                         "(you'll get an email to confirm first)")
    ap.add_argument("--rename", metavar="NAME", help="change the name you paint under; your frames and place on "
                         "the leaderboard stay yours")
    ap.add_argument("--forget-key", action="store_true", help="sign up again instead of using the saved key")
    ap.add_argument("--show-key", action="store_true", help="print this computer's saved key, for painting under "
                    "the same name on another computer, and stop")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = keep going)")
    ap.add_argument("--exit-when-done", action="store_true", help="stop when there is no work left instead of waiting")
    ap.add_argument("--status", action="store_true", help="say what the painter running on this computer is doing "
                    "(from another window), and where its log is")
    ap.add_argument("--stop", action="store_true", help="ask the painter running on this computer to stop once the "
                    "frame it's on is done")
    ap.add_argument("--render", choices=["auto", "only", "never"], default="auto",
                    help="make 3D renders with Blender: when there's nothing to paint (auto), instead of painting "
                         "(only; no painting model or strong GPU needed), or never")
    ap.add_argument("--blender", metavar="PATH", help="Blender to render with (found automatically if installed; "
                         "'download' fetches the project's own copy from blender.org)")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir(),
                    help="where downloaded 3D model data goes (default %(default)s)")
    ap.add_argument("--cache-gb", type=float, default=20, help="most space the 3D model data may take (default %(default)s)")
    ap.add_argument("--clean", action="store_true", help="delete the downloaded 3D model data and stop")
    ap.add_argument("--edition", choices=["flux", "gpt", "both"], default=os.environ.get("YATINYPRAGUE_EDITION"),
                    help="which map to paint: flux (the main map, on your GPU, free), gpt (the GPT version, with "
                         "OpenAI's image model on your own API key) or both at once. Asked the first time in a "
                         "terminal and remembered; passing it changes the remembered answer")
    ap.add_argument("--openai-key", help="your OpenAI API key for the GPT version (better: set OPENAI_API_KEY)")
    ap.add_argument("--budget", type=float, default=5.0,
                    help="for the GPT version: stop before your OpenAI key has paid more than this many US dollars "
                         "in this run (default %(default)s)")
    ap.add_argument("--no-corrections", action="store_true",
                    help="don't help with corrections to the map (a statue painted as a tree, say). They need an "
                         "extra download of about 7.5 GB, made only when corrections are waiting")
    ap.add_argument("--export-prompt-embeds", metavar="FILE", help=argparse.SUPPRESS)
    ap.add_argument("--preview-hint", nargs=2, metavar=("RENDER", "OUT"), help=argparse.SUPPRESS)
    ap.add_argument("--hint", help=argparse.SUPPRESS)
    ap.add_argument("--demo", action="store_true", help="show what painting looks like, without signing up, "
                    "downloading the model or using the GPU (3 pretend frames; --max-frames for more)")
    ap.add_argument("--demo-step", type=float, default=2.5, help=argparse.SUPPRESS)
    ap.add_argument("--plain", action="store_true", help="write one plain line per event, without colours or a "
                    "live status line (automatic for AI coding assistants and when the output isn't a terminal; "
                    "also YATINYPRAGUE_PLAIN=1)")
    ap.add_argument("--lang", choices=["en", "cs"], help="the language to talk in: en (English) or cs (Czech); "
                    "by default the computer's own (also YATINYPRAGUE_LANG)")
    a = ap.parse_args()
    global LANG, CONSOLE, PLAIN
    LANG = a.lang or system_lang()
    if PLAIN := plain_wanted(a.plain):
        CONSOLE = Console(highlight=False, theme=THEME, force_terminal=False)

    if a.demo:
        return demo(a)
    if a.export_prompt_embeds:
        return export_prompt_embeds(a.export_prompt_embeds, a.hint)
    if a.preview_hint:
        return preview_hint(*a.preview_hint, a.hint or sys.exit("--preview-hint needs --hint"))
    if a.clean:
        import shutil
        n = folder_bytes(a.cache_dir)
        shutil.rmtree(a.cache_dir, ignore_errors=True)
        log(tr(f"Deleted {gb(n)} of 3D model data from {a.cache_dir}.", f"Smazáno {gb(n)} dat 3D modelu z {a.cache_dir}.")
            if n else tr(f"Nothing to delete in {a.cache_dir}.", f"V {a.cache_dir} není co mazat."))
        return
    if a.status:
        return RUN.show_status()
    if a.stop:
        return RUN.request_stop()
    if not a.server:
        ap.error("--server is required (or download the client from the map's website, which fills it in)")
    server = a.server.rstrip("/")
    if a.show_key:
        return show_key(server)
    RUN.acquire()
    if not CONSOLE.is_terminal:
        log(tr(f"log: {RUN.log_path}; from another window, --status shows what the painter is doing and --stop "
               "stops it once the current frame is done",
               f"log: {RUN.log_path}; z jiného okna --status ukáže, co malování dělá, a --stop ho zastaví, "
               "jakmile dokončí rozdělané políčko"))

    if a.rename and not a.token and not a.forget_key and not (load_keys().get(server) or {}).get("token"):
        a.name = a.rename  # not signed up yet: just sign up under that name
        a.rename = None
    srv = Server(server, get_token(server, a))
    me = srv.request("GET", "/api/me")
    if me.status_code != 200:
        sys.exit(tr(f"The server didn't accept your key: {me.json().get('error', me.status_code)}",
                    f"Server nepřijal váš klíč: {me.json().get('error', me.status_code)}"))
    if a.rename:
        rename(srv, server, a.rename)
        me = srv.request("GET", "/api/me")
    offer_newsletter(srv, server, a.newsletter)
    edition = "flux" if a.render == "only" else choose_edition(a, srv, server)
    if edition != "gpt" and a.render != "only":
        if why := paint_shortfall():
            sys.exit(tr(f"This computer can't paint the main map: {why}. It can still make the 3D renders frames are "
                        "painted from (start again with --render only), or paint the GPT version with OpenAI (--edition gpt).",
                        f"Tento počítač nezvládne malovat hlavní mapu: {why}. Pořád ale může dělat 3D rendery, ze kterých "
                        "se maluje (spusťte znovu s --render only), nebo malovat verzi GPT přes OpenAI (--edition gpt)."))
        device, device_name = pick_device()
    if a.blender == "download":
        save_keys({k: v for k, v in load_keys().items() if k != "blender_declined"})
        a.blender = None
        if not portable_build():
            sys.exit(tr(f"There's no Blender {PORTABLE_BLENDER} download for this computer; install Blender from {BLENDER_PAGE}",
                        f"Pro tento počítač není Blender {PORTABLE_BLENDER} ke stažení; nainstalujte Blender z {BLENDER_PAGE}"))
        if not portable_exe():
            download_blender()
    blender = None if a.render == "never" else find_blender(a.blender)
    need_blender = tr(f"--render only needs Blender {'.'.join(map(str, BLENDER_MIN))} or newer: install it from "
                      f"{BLENDER_PAGE} or pass --blender PATH",
                      f"--render only potřebuje Blender {'.'.join(map(str, BLENDER_MIN))} nebo novější: nainstalujte ho "
                      f"z {BLENDER_PAGE}, nebo zadejte --blender CESTA")
    if a.render == "only" and not blender and not portable_build():
        sys.exit(need_blender)
    if not blender and a.render != "never" and not a.blender:
        blender = offer_blender(a.render)
        if a.render == "only" and not blender:
            sys.exit(need_blender)
    watch_ctrl_c()  # after the questions above, which need Ctrl+C to work as usual

    places = Places(srv)
    renderer = Renderer(srv, places.info, blender, a.cache_dir, a.cache_gb) if blender else None
    if renderer and (why := renderer.ready()):
        if a.render == "only":
            sys.exit(tr(f"Can't render: {why}.", f"Nemohu renderovat: {why}."))
        renderer = None
    if edition == "gpt":
        painter = OpenAIPainter(get_openai_key(a), a.budget, srv)
        session = Session(srv, server, me.json(), "OpenAI", places, renderer,
                          blender_missing=a.render == "auto" and not blender, gpt=painter)
        session.header()
        try:
            session.run(None, None, a.max_frames, a.exit_when_done, None, None)
        except KeyboardInterrupt:
            session.stopped()
        else:
            session.summary(final=True)
        return session.offer_cleanup()
    if a.render == "only":
        session = Session(srv, server, me.json(), "this computer", places, renderer, blender_missing=False)
        session.header()
        try:
            session.run(None, None, a.max_frames, a.exit_when_done, None, None)
        except KeyboardInterrupt:
            session.stopped()
        else:
            session.summary(final=True)
        return session.offer_cleanup()

    from diffusers.utils import logging as dlog
    dlog.set_verbosity_error()
    dlog.disable_progress_bar()
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    if device == "cuda" and torch.cuda.get_device_properties(0).total_memory < PAINT_SAFE_VRAM:
        mem = gb(torch.cuda.get_device_properties(0).total_memory)
        log(tr(f"[warn]![/] This card has {mem} of memory. 2048 px painting can exceed even 16 GB of dedicated GPU memory, so it "
               "may run out of memory; if it does, the painter stops and says so. Thanks for trying it!",
               f"[warn]![/] Tato karta má {mem} paměti. Malování ve 2048 px může překročit i 16 GB vyhrazené paměti, takže jí může "
               "paměť dojít; pokud ano, program se zastaví a řekne to. Díky, že to zkoušíte!"))
    session = Session(srv, server, me.json(), device_name, places, renderer, blender_missing=a.render == "auto" and not blender)
    session.setup_corrections(not a.no_corrections, device)
    gpt_session = None
    if edition == "both":
        gpt_session = Session(srv, server, me.json(), "OpenAI", places, gpt=OpenAIPainter(get_openai_key(a), a.budget, srv))
    session.header()
    if gpt_session:
        gpt_session.header()
    CACHE.mkdir(parents=True, exist_ok=True)
    emb_path = plain_embeds(srv)
    prompt_embeds = load_file(emb_path)["prompt_embeds"].to(device)
    # the GPT version starts at once, and keeps going while the free model downloads and loads
    alongside = paint_alongside(gpt_session, a.max_frames, a.exit_when_done) if gpt_session else None
    t = time.time()
    RUN.write_status(tr("loading the painting model (on the first start, downloading it)",
                        "načítám malovací model (při prvním spuštění ho stahuji)"))
    pipe = load_pipeline(device)
    took = duration(time.time() - t)
    log(tr(f"[ok]✓[/] Painting model ready on {device_name} ({took})", f"[ok]✓[/] Malovací model je připraven na {device_name} ({took})")
        if CONSOLE.is_terminal else tr(f"ready on {device_name}", f"připraveno na {device_name}"))

    try:
        session.run(pipe, prompt_embeds, a.max_frames, a.exit_when_done, torch, Image)
        if alongside:
            alongside.join()
    except KeyboardInterrupt:
        session.stopped()
    else:
        session.summary(final=True)
    if gpt_session:
        gpt_session.summary(final=True)
    session.offer_cleanup()


class Session:
    """The painting loop and everything it tells the volunteer."""

    def __init__(self, srv: Server, server: str, me: dict, device_name: str, places: Places,
                 renderer: Renderer | None = None, blender_missing: bool = False, gpt: OpenAIPainter | None = None):
        self.srv, self.server, self.me, self.device = srv, server, me, device_name
        self.gpt = gpt  # painting the GPT version of the map with OpenAI
        self.map = f"{server}/map?edition=gpt" if gpt else f"{server}/map"
        self.places, self.renderer, self.blender_missing = places, renderer, blender_missing
        self.done, self.seconds, self.started = 0, 0.0, time.time()
        self.rendered, self.render_seconds = 0, 0.0
        self.progress = None
        self.busy = False
        # corrections to the map (a statue "painted" as a tree): None when this client doesn't make them,
        # else "absent" (the text encoder isn't downloaded), "downloading" or "ready"
        self.corrections: str | None = None
        self.corrected = 0
        self.step_secs: float | None = None  # how long a painting step takes here, to keep the bar moving
        RUN.sessions.append(self)

    def now(self, activity: str) -> None:
        """Say what this session is doing, for --status."""
        RUN.write_status(activity, key="gpt" if self.gpt else "main")

    def setup_corrections(self, enabled: bool, device: str) -> None:
        if not enabled or self.gpt:
            return
        if why := can_correct(device):
            log(tr(f"[dim]This computer won't help with corrections to the map: {why}.[/]",
                   f"[dim]Tento počítač nebude pomáhat s opravami mapy: {why}.[/]") if CONSOLE.is_terminal
                else tr(f"not helping with corrections: {why}", f"bez oprav mapy: {why}"))
            return
        self.corrections = "ready" if encoder_downloaded() else "absent"

    def corrections_waiting(self, r: requests.Response) -> None:
        """The server says how many corrections wait; fetch the text encoder in the background when some do."""
        if self.corrections != "absent" or not int(r.headers.get("x-corrections-waiting") or 0):
            return
        self.corrections = "downloading"
        log(tr("Some corrections to the map are waiting. Downloading the text model they need (about 7.5 GB) in "
               "the background; painting goes on meanwhile. Start with --no-corrections to skip this.",
               "Na mapě čekají opravy. Na pozadí stahuji textový model, který k nim je potřeba (asi 7,5 GB); "
               "malování mezitím pokračuje. Spuštěním s --no-corrections to přeskočíte."))

        def fetch():
            try:
                download_encoder(quiet=True)
                self.corrections = "ready"
                log(tr("[ok]✓[/] The text model is downloaded: this computer can now help with corrections.",
                       "[ok]✓[/] Textový model je stažený: tento počítač teď může pomáhat s opravami.")
                    if CONSOLE.is_terminal else tr("text model downloaded; helping with corrections now",
                                                   "textový model stažen; pomáhám s opravami"))
            except Exception as e:  # noqa: BLE001 - try again the next time corrections wait
                self.corrections = "absent"
                log(tr(f"[warn]![/] Couldn't download the text model for corrections ({e}). Trying again later.",
                       f"[warn]![/] Textový model pro opravy se nepodařilo stáhnout ({e}). Zkusím to později."))

        threading.Thread(target=fetch, daemon=True).start()

    # ---------------------------------------------------------------- numbers
    def city(self) -> str | None:
        try:
            o = self.srv.request("GET", "/api/overview" + ("?edition=gpt" if self.gpt else ""), tries=2).json()
            pct = 100 * o["accepted"] / o["total"] if o["total"] else 0
            return tr(f"{num(o['accepted'])} of {num(o['total'])} frames painted ({pct:.2f}%)",
                      f"namalováno {num(o['accepted'])} z {num(o['total'])} políček ({dec(pct, 2)} %)")
        except (ValueError, KeyError):
            return None

    def you(self) -> str:
        m = self.me
        if self.gpt:
            n = m.get("gpt_accepted", 0)
            usd = m.get("gpt_usd", 0)
            spent = tr(f"; your OpenAI key has paid ${usd:.2f} for it in all", f"; váš klíč u OpenAI za ně celkem zaplatil "
                       f"{dec(usd, 2)} $") if usd else ""
            if not n:
                return tr("no frames on the GPT map yet", "na mapě GPT zatím žádná políčka") + spent
            return tr(f"{num(n)} {'frame' if n == 1 else 'frames'} on the GPT map",
                      f"{num(n)} {plural(n, 'políčko', 'políčka', 'políček')} na mapě GPT") + spent
        r = m.get("rendered") or 0
        renders = tr(f"{num(r)} {'3D render' if r == 1 else '3D renders'}",
                     f"{num(r)} {plural(r, '3D render', '3D rendery', '3D renderů')}") if r else ""
        if not m.get("accepted"):
            return (renders + tr(" made", " hotovo")) if renders else tr("no frames on the map yet", "na mapě zatím žádná políčka")
        n = m["accepted"]
        rank = tr(f", {ordinal(m['rank'])} of {num(m['painters'])} painters",
                  f", {ordinal(m['rank'])} z {num(m['painters'])} malířů") if m.get("rank") else ""
        return tr(f"{num(n)} frames on the map{rank}", f"{num(n)} {plural(n, 'políčko', 'políčka', 'políček')} na mapě{rank}") \
            + (f", {renders}" if renders else "")

    def check_verdicts(self) -> None:
        """Tell the volunteer when the reviewer has checked their earlier paintings and renders."""
        r = self.srv.request("GET", "/api/me", tries=2)
        if r.status_code != 200:
            return
        old, new = self.me, r.json()
        self.me = new
        change = lambda k: new.get(k, 0) - old.get(k, 0)  # noqa: E731
        def passed(n: int, where: str) -> str:
            return tr(f"[ok]✓[/] {'Your painting' if n == 1 else f'{n} of your paintings'} passed the check "
                      f"and {'is' if n == 1 else 'are'} on the {where} now",
                      f"[ok]✓[/] {'Váš obraz prošel' if n == 1 else f'{n} vašich obrazů prošlo'} kontrolou "
                      f"a {'je' if n == 1 else 'jsou'} teď na {'mapě GPT' if where == 'GPT map' else 'mapě'}")

        if self.gpt:
            if (n := change("gpt_accepted")) > 0:
                log(passed(n, "GPT map"))
            if (n := change("gpt_rejected")) > 0:
                log(tr(f"[warn]![/] {'A painting' if n == 1 else f'{n} paintings'} didn't line up with the 3D render "
                       "closely enough and will be painted again",
                       f"[warn]![/] {'Jeden obraz' if n == 1 else f'{n} obrazů'} dost přesně nesedí na 3D render "
                       "a namaluje se znovu"))
            return
        if (n := change("accepted")) > 0:
            log(passed(n, "map"))
        if (n := change("rejected")) > 0:
            log(tr(f"[warn]![/] {'A painting' if n == 1 else f'{n} paintings'} didn't pass the automatic check "
                   "and will be painted again. If this keeps happening, please update the client.",
                   f"[warn]![/] {'Jeden obraz neprošel' if n == 1 else f'{n} obrazů neprošlo'} automatickou kontrolou "
                   "a namaluje se znovu. Pokud se to opakuje, stáhněte si prosím nový program."))
        if (n := change("rendered")) > 0:
            log(tr(f"[ok]✓[/] {'Your 3D render' if n == 1 else f'{n} of your 3D renders'} passed the check "
                   f"and {'is' if n == 1 else 'are'} ready to paint",
                   f"[ok]✓[/] {'Váš 3D render prošel' if n == 1 else f'{n} vašich 3D renderů prošlo'} kontrolou "
                   f"a {'je' if n == 1 else 'jsou'} připraven{'' if n == 1 else 'y'} k malování"))
        if (n := change("render_rejected")) > 0:
            log(tr(f"[warn]![/] {'A 3D render' if n == 1 else f'{n} 3D renders'} didn't match the neighbouring frames "
                   "and will be made again. If this keeps happening, please update Blender and the client.",
                   f"[warn]![/] {'Jeden 3D render nesedí' if n == 1 else f'{n} 3D renderů nesedí'} na sousední políčka "
                   "a udělá se znovu. Pokud se to opakuje, aktualizujte prosím Blender a program."))

    # ---------------------------------------------------------------- output
    def render_note(self) -> str | None:
        if self.renderer:
            r = self.renderer
            when = (tr("Making 3D renders", "Dělám 3D rendery") if self.device == "this computer" else
                    tr("Also making 3D renders when there's nothing to paint", "Když není co malovat, dělám i 3D rendery"))
            cap = f"{r.cap / 2**30:.0f}"
            return tr(f"{when} with Blender {r.blender_version}. The 3D model data goes to {r.dir} "
                      f"(at most {cap} GB; --cache-dir to change)",
                      f"{when} v Blenderu {r.blender_version}. Data 3D modelu jdou do {r.dir} "
                      f"(nejvýš {cap} GB; změníte pomocí --cache-dir)")
        if self.blender_missing:
            if portable_build():
                return tr(f"Start once with --blender download (or install Blender from {BLENDER_PAGE}) to also help make "
                          "the 3D renders that frames are painted from",
                          f"Spusťte jednou s --blender download (nebo nainstalujte Blender z {BLENDER_PAGE}) a pomáhejte "
                          "i s 3D rendery, ze kterých se maluje")
            return tr(f"Install Blender ({BLENDER_PAGE}) to also help make the 3D renders that frames are painted from",
                      f"Nainstalujte Blender ({BLENDER_PAGE}) a pomáhejte i s 3D rendery, ze kterých se maluje")
        return None

    def header(self) -> None:
        city = self.city()
        note = self.render_note()
        if self.device == "this computer":
            doing, on = tr("Rendering", "Renderuji"), tr("this computer", "tomto počítači")
        else:
            doing = tr("Painting the GPT version", "Maluji verzi GPT") if self.gpt else tr("Painting", "Maluji")
            on = self.device
        name = self.me["name"]
        if not CONSOLE.is_terminal:
            log(tr(f"{doing.lower()} as {name} on {on}", f"{doing.lower()} jako {name} na {on}")
                + (tr(f"; the city so far: {city}", f"; město zatím: {city}") if city else ""))
            if self.gpt:
                log(tr(f"spending at most ${self.gpt.budget:.2f} of your OpenAI credit in this run (--budget to change)",
                       f"utratím nejvýš {dec(self.gpt.budget, 2)} $ z vašeho kreditu u OpenAI (změníte pomocí --budget)"))
            if note:
                log(note)
            return
        label = lambda s: f"[dim]{s:<{width}}[/]"
        you, town = tr("You", "Vy"), tr("The city", "Město")
        width = max(len(you), len(town)) + 2
        lines = [tr(f"{doing} as [bold accent]{name}[/] on {on}", f"{doing} jako [bold accent]{name}[/] na {on}"), "",
                 label(you) + self.you()]
        if city:
            lines.append(label(town) + city)
        if self.me.get("random_name"):
            lines.append(tr('[dim]Want your own name? Start with [/]--rename "Your name"[dim] once; your frames stay yours.[/]',
                            '[dim]Chcete vlastní jméno? Spusťte jednou s [/]--rename "Vaše jméno"[dim]; políčka vám zůstanou.[/]'))
        if self.gpt:
            lines.append(tr(f"Spending at most [bold]${self.gpt.budget:.2f}[/] of your OpenAI credit in this run "
                            "[dim](--budget to change)[/]",
                            f"Utratím nejvýš [bold]{dec(self.gpt.budget, 2)} $[/] z vašeho kreditu u OpenAI "
                            "[dim](změníte pomocí --budget)[/]"))
        if note:
            lines.append(f"[dim]{note}[/]")
        lines += ["", tr(f"[dim]See the map at[/] [accent]{self.map}[/][dim] · stop any time with Ctrl+C[/]",
                         f"[dim]Mapa je na[/] [accent]{self.map}[/][dim] · zastavíte kdykoli pomocí Ctrl+C[/]")]
        CONSOLE.print(Panel("\n".join(lines), title="[bold accent]Yet Another Tiny Prague[/]", title_align="left",
                            border_style="accent", expand=False, padding=(1, 2)))

    def summary(self, final: bool = False) -> None:
        if not self.done and not self.rendered:
            return
        city = self.city()
        what = []
        if self.done:
            n, each = self.done, f"{self.seconds / self.done:.0f}"
            spent = tr(f", ${self.gpt.spent:.2f} of OpenAI credit", f", {dec(self.gpt.spent, 2)} $ z kreditu u OpenAI") \
                if self.gpt else ""
            what.append(tr(f"{num(n)} {'frame' if n == 1 else 'frames'} painted, about {each} s each",
                           f"namalováno {num(n)} {plural(n, 'políčko', 'políčka', 'políček')}, asi {each} s na každé") + spent)
        if self.rendered:
            n, each = self.rendered, f"{self.render_seconds / self.rendered:.0f}"
            what.append(tr(f"{num(n)} 3D {'render' if n == 1 else 'renders'} made, about {each} s each",
                           f"hotovo {num(n)} {plural(n, '3D render', '3D rendery', '3D renderů')}, asi {each} s na každý"))
        line = (tr(f"this session: {'; '.join(what)}; you: {self.you()}", f"toto spuštění: {'; '.join(what)}; vy: {self.you()}")
                + (tr(f"; city: {city}", f"; město: {city}") if city else ""))
        if not CONSOLE.is_terminal:
            log(line)
            return
        RUN.write_log(line)
        took = duration(time.time() - self.started)
        n = self.done + self.rendered
        title = (tr(f"This session · {took}", f"Toto spuštění · {took}") if final else
                 tr(f"After {num(n)} frames · {took}", f"Po {num(n)} {plural(n, 'políčku', 'políčkách', 'políčkách')} · {took}"))
        you, town = tr("You", "Vy"), tr("The city", "Město")
        width = max(len(you), len(town)) + 2
        lines = [f"[ok]✓[/] {w}" for w in what] + ["", f"[dim]{you:<{width}}[/]{self.you()}"]
        if city:
            lines.append(f"[dim]{town:<{width}}[/]{city}")
        CONSOLE.print(Panel("\n".join(lines), title=f"[bold]{title}[/]", title_align="left", border_style="accent",
                            expand=False, padding=(0, 2)))

    def stopped(self) -> None:
        if self.progress:
            self.progress.stop()
        if self.renderer and self.renderer.job:
            self.renderer.release()
            log(tr("Stopped. The frames you were rendering go back to the pool.",
                   "Zastaveno. Políčka, která jste renderovali, se vracejí ostatním."))
        elif self.busy:
            log(tr("Stopped. The frame you were painting goes back to the pool after a while.",
                   "Zastaveno. Rozmalované políčko se za chvíli vrátí ostatním."))
        else:
            log(tr("Stopped.", "Zastaveno."))
        self.summary(final=True)
        if self.done or self.rendered:
            log(tr("Thank you for helping!", "Děkujeme za pomoc!") + ("" if not CONSOLE.is_terminal else
                tr(" The same command starts again later.", " Stejným příkazem můžete kdykoli pokračovat.")))

    def offer_cleanup(self) -> None:
        """When the client stops: offer to delete the 3D model data (in a terminal), or say where it is."""
        r = self.renderer
        size = folder_bytes(r.dir) if r else 0
        if not size:
            return
        if not interactive():
            log(tr(f"The 3D model data stays in {r.dir} ({gb(size)}) for next time; --clean deletes it.",
                   f"Data 3D modelu zůstávají v {r.dir} ({gb(size)}) na příště; --clean je smaže."))
            return
        if yes(ask(tr(f"Delete the downloaded 3D model data ({gb(size)} in {r.dir})? Keeping it saves downloading "
                      "it again next time. [y/N] ",
                      f"Smazat stažená data 3D modelu ({gb(size)} v {r.dir})? Když je necháte, příště se nemusí "
                      "stahovat znovu. [a/N] "))):
            log(tr(f"Deleted {gb(r.clean())}.", f"Smazáno {gb(r.clean())}."))

    # ---------------------------------------------------------------- the loop
    def run(self, pipe, prompt_embeds, max_frames: int, exit_when_done: bool, torch, Image, live: bool = True) -> None:
        """Paint (unless pipe is None: render only); make renders when there's nothing to paint.
        live=False leaves the status line to another session painting alongside this one."""
        tty = CONSOLE.is_terminal and live
        self.progress = Progress(SpinnerColumn(style="accent"), TextColumn("{task.description}"),
                                 BarColumn(bar_width=28), TextColumn("{task.fields[stage]}", style="dim"),
                                 TimeElapsedColumn(), console=CONSOLE, transient=True, disable=not tty)
        with self.progress:
            while not max_frames or self.done + self.rendered < max_frames:
                if RUN.stop_requested():
                    return
                RUN.write_status()
                if self.gpt and not self.gpt.can_afford_another():
                    if not self.gpt.spent:
                        log(tr(f"Your budget of ${self.gpt.budget:.2f} is less than a frame is likely to cost "
                               f"(about ${self.gpt.next_cost():.2f}). Start again with a higher --budget.",
                               f"Váš rozpočet {dec(self.gpt.budget, 2)} $ je menší, než nejspíš stojí jedno políčko "
                               f"(asi {dec(self.gpt.next_cost(), 2)} $). Spusťte znovu s vyšším --budget."))
                    else:
                        log(tr(f"Stopping: another frame would take this run over your budget of ${self.gpt.budget:.2f} "
                               f"(${self.gpt.spent:.2f} spent). Start again with a higher --budget to paint more.",
                               f"Končím: další políčko by přesáhlo váš rozpočet {dec(self.gpt.budget, 2)} $ "
                               f"(utraceno {dec(self.gpt.spent, 2)} $). Pro další malování spusťte znovu s vyšším --budget."))
                    return
                if pipe is not None or self.gpt:
                    r = self.srv.request("POST", "/api/claim", json={"edition": "gpt"} if self.gpt else
                                         {"pipeline": PIPELINE, "corrections": self.corrections == "ready"})
                    self.corrections_waiting(r)
                    if r.status_code == 200:
                        job = r.json()
                        if self.gpt:
                            self.paint_gpt(job)
                        elif job.get("kind") == "correction":
                            pipe = self.correct(job, pipe, prompt_embeds, torch, Image)
                            continue
                        else:
                            self.paint(job, pipe, prompt_embeds, torch, Image)
                        if self.done % SUMMARY_EVERY == 0:
                            self.summary()
                        continue
                    if r.status_code != 204:
                        sys.exit(tr(f"The server refused: {r.json().get('error', r.status_code)}",
                                    f"Server odmítl: {r.json().get('error', r.status_code)}"))
                if self.renderer and self.render_job():
                    continue
                if exit_when_done:
                    log(tr("Nothing is left to do right now. Thank you!", "Teď už není co dělat. Děkujeme!"))
                    return
                self.wait()

    def render_job(self) -> bool:
        """Claim and make one render job; False when there was none."""
        job = self.renderer.claim()
        if not job:
            return False
        self.now(tr("making 3D renders", "dělám 3D rendery"))
        before = self.rendered

        def done(fid: str, secs: float, check: bool) -> None:
            self.rendered += 1
            self.render_seconds += secs
            where = self.places.describe(fid)
            what = tr("Re-rendered as a check", "Kontrolně přerenderováno") if check else tr("Rendered", "Renderováno")
            log(f"[ok]✓[/] {what} [place]{where}[/]  [dim]{secs:.0f} s · #{self.rendered}[/]" if CONSOLE.is_terminal
                else tr(f"{what.lower()} {fid} ({where}) in {secs:.0f} s ({self.rendered} so far)",
                        f"{what.lower()} {fid} ({where}) za {secs:.0f} s (celkem {self.rendered})"))
            if self.rendered % SUMMARY_EVERY == 0:
                self.summary()

        try:
            self.renderer.run(job, self.progress, self.places.describe, done)
        except (RuntimeError, OSError, requests.RequestException) as e:
            log(tr(f"[warn]![/] The render job stopped: {e}", f"[warn]![/] Renderování se zastavilo: {e}"))
            time.sleep(30)
        if self.rendered > before:
            self.check_verdicts()
        return True

    def paint_gpt(self, job: dict) -> None:
        """Paint one frame of the GPT version with OpenAI and upload it."""
        from PIL import Image
        srv, p = self.srv, job["params"]
        if p.get("api") != "images/edits":
            sys.exit(tr("The server paints the GPT version in a way this client doesn't know. Please download the latest client.",
                        "Server maluje verzi GPT způsobem, který tento program nezná. Stáhněte si prosím nový program."))
        where = self.places.describe(job["frame_id"])
        self.now(tr(f"painting {job['frame_id']} of the GPT version ({where})",
                    f"maluji {job['frame_id']} verze GPT ({where})"))
        task = self.progress.add_task(tr(f"Painting · [place]{where}[/]", f"Maluji · [place]{where}[/]"), total=None,
                                      stage=tr("fetching the 3D render", "stahuji 3D render"))
        self.busy = True
        stop = threading.Event()

        def keep_claim():
            while not stop.wait(240):
                srv.request("POST", f"/api/heartbeat/{job['lease_id']}", tries=2)

        threading.Thread(target=keep_claim, daemon=True).start()
        t = time.time()
        try:
            render = Image.open(io.BytesIO(srv.request("GET", job["input_url"]).content)).convert("RGB")
            px = gpt_px(p)  # the size OpenAI paints at, 2048 px from the full render
            if render.size != (px, px):
                render = render.resize((px, px), Image.LANCZOS)
            buf = io.BytesIO()
            render.save(buf, "JPEG", quality=95)
            self.progress.update(task, stage=tr(f"OpenAI is painting it ({p['model']})", f"OpenAI ho maluje ({p['model']})"))
            data, cost = self.gpt.paint(buf.getvalue(), p)
        except OpenAIError as e:
            stop.set()
            self.progress.remove_task(task)
            self.busy = False
            log(tr(f"[warn]![/] OpenAI didn't paint {where}: {e}. The frame goes back to the pool after a while.",
                   f"[warn]![/] OpenAI nenamalovalo {where}: {e}. Políčko se za chvíli vrátí ostatním."))
            time.sleep(10)
            return
        finally:
            stop.set()
        secs = time.time() - t

        self.progress.update(task, stage=tr("uploading", "odesílám"))
        out = Image.open(io.BytesIO(data)).convert("RGB")
        if out.size != (px, px):
            out = out.resize((px, px), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, "WEBP", quality=90, method=6)
        up = srv.request("PUT", f"/api/result/{job['lease_id']}", data=buf.getvalue(), headers={
            "content-type": "image/webp", "x-pipeline": f"{p['model']} {json.dumps(p['options'], sort_keys=True)}",
            "x-device": f"OpenAI {p['model']}", "x-seconds": f"{secs:.1f}", "x-cost": f"{cost:.5f}"})
        self.progress.remove_task(task)
        self.busy = False
        if up.status_code != 200:
            log(tr(f"[warn]![/] The upload of {where} wasn't accepted: {up.json().get('error', up.status_code)}",
                   f"[warn]![/] Obraz {where} nebyl přijat: {up.json().get('error', up.status_code)}"))
            return
        self.done += 1
        self.seconds += secs
        if CONSOLE.is_terminal:
            link = f"{self.map}&f={job['frame_id']}"
            log(tr(f"[ok]✓[/] Painted [place]{where}[/]  [dim]{secs:.0f} s · ${cost:.3f} · ${self.gpt.spent:.2f} of "
                   f"${self.gpt.budget:.2f} · #{self.done} · [link={link}]see it on the map[/link][/]",
                   f"[ok]✓[/] Namalováno [place]{where}[/]  [dim]{secs:.0f} s · {dec(cost, 3)} $ · {dec(self.gpt.spent, 2)} "
                   f"z {dec(self.gpt.budget, 2)} $ · #{self.done} · [link={link}]na mapě[/link][/]"))
        else:
            log(tr(f"painted {job['frame_id']} ({where}) in {secs:.0f} s for ${cost:.3f} "
                   f"(${self.gpt.spent:.2f} this run, {self.done} frames)",
                   f"namalováno {job['frame_id']} ({where}) za {secs:.0f} s za {dec(cost, 3)} $ "
                   f"({dec(self.gpt.spent, 2)} $ v tomto spuštění, {self.done} políček)"))
        self.check_verdicts()

    def wait(self) -> None:
        what = (tr("Nothing to render right now", "Teď není co renderovat") if self.device == "this computer" else
                tr("No frames are waiting right now", "Teď nečekají žádná políčka"))
        self.now(tr("waiting for work", "čekám na práci"))
        if not CONSOLE.is_terminal:
            log(tr(f"{what.lower()}, checking again in a minute", f"{what.lower()}, zkusím to znovu za minutu"))
            for _ in range(60):
                if RUN.stop_requested():
                    return
                time.sleep(1)
            return
        task = self.progress.add_task(what, total=None, stage=tr("checking again in a minute", "zkusím to znovu za minutu"))
        for left in range(60, 0, -1):
            if RUN.stop_requested():
                break
            self.progress.update(task, stage=tr(f"checking again in {left} s", f"znovu za {left} s"))
            time.sleep(1)
        self.progress.remove_task(task)

    def correct(self, job: dict, pipe, prompt_embeds, torch, Image):
        """A correction: encode the organiser's hint with the text model, then "paint" a trial of the frame
        with it. The two models don't fit in memory together, so the painting model is unloaded meanwhile
        and loaded again afterwards; returns it."""
        import gc
        srv, p = self.srv, job["params"]
        if p["pipeline"] != PIPELINE:
            sys.exit(tr("The server paints with a different setup. Please download the latest client.",
                        "Server maluje s jiným nastavením. Stáhněte si prosím nový program."))
        where = self.places.describe(job["frame_id"])
        self.now(tr(f"making a correction to {job['frame_id']} ({where})", f"dělám opravu {job['frame_id']} ({where})"))
        device = str(prompt_embeds.device).split(":")[0]
        task = self.progress.add_task(tr(f"Making a correction · [place]{where}[/]", f"Dělám opravu · [place]{where}[/]"),
                                      total=None, stage=tr("reading the correction", "čtu opravu"))
        self.busy = True
        stop = threading.Event()

        def keep_claim():
            while not stop.wait(240):
                srv.request("POST", f"/api/heartbeat/{job['lease_id']}", tries=2)

        threading.Thread(target=keep_claim, daemon=True).start()
        uploaded = False
        try:
            # empty the model itself: the painting loop still holds the pipeline object
            pipe.transformer = pipe.vae = None
            del pipe
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()
            self.progress.update(task, stage=tr("encoding it with the text model", "převádím ji textovým modelem"))
            prompt = prompt_with(p["hint"])
            pe = encode_prompts([prompt], device)[0]
            up = srv.request("PUT", f"/api/correction/{job['lease_id']}/embeds", data=embeds_bytes(pe, prompt),
                             headers={"content-type": "application/octet-stream"})
            uploaded = up.status_code == 200
            if not uploaded:
                log(tr(f"[warn]![/] The correction of {where} wasn't accepted: {up.json().get('error', up.status_code)}",
                       f"[warn]![/] Oprava {where} nebyla přijata: {up.json().get('error', up.status_code)}"))
        except Exception as e:  # noqa: BLE001 - out of memory and the like: it goes to someone else after a while
            log(tr(f"[warn]![/] Couldn't make the correction of {where}: {e}. It goes to someone else after a while.",
                   f"[warn]![/] Opravu {where} se nepodařilo udělat: {e}. Za chvíli ji dostane někdo jiný."))
        finally:
            stop.set()
            self.progress.update(task, stage=tr("loading the painting model again", "znovu načítám malovací model"))
            pipe = load_pipeline(device)
            self.progress.remove_task(task)
            self.busy = False
        if uploaded:
            self.paint(job, pipe, prompt_embeds, torch, Image, embeds=pe.to(prompt_embeds.device))
        return pipe

    def paint(self, job: dict, pipe, prompt_embeds, torch, Image, embeds=None) -> None:
        """Paint one frame: with the plain prompt, the frame's own (a landmark hint), or for a correction
        the embeddings just made from its hint."""
        srv, p = self.srv, job["params"]
        if p["pipeline"] != PIPELINE:
            sys.exit(tr("The server paints with a different setup. Please download the latest client.",
                        "Server maluje s jiným nastavením. Stáhněte si prosím nový program."))
        check, correction = job.get("kind") == "check", job.get("kind") == "correction"
        where = self.places.describe(job["frame_id"])
        kind = (tr("Repainting a finished frame as a check", "Kontrolně přemalovávám hotové políčko") if check else
                tr("Painting a correction", "Maluji opravu") if correction else tr("Painting", "Maluji"))
        what = f"{kind} · [place]{where}[/]"
        self.now(f"{kind[0].lower()}{kind[1:]} {job['frame_id']} ({where})")
        task = self.progress.add_task(what, total=p["steps"] + 2, stage=tr("fetching the 3D render", "stahuji 3D render"))
        self.busy = True

        render = Image.open(io.BytesIO(srv.request("GET", job["input_url"]).content)).convert("RGB")
        render = render.resize((FRAME_PX, FRAME_PX), Image.LANCZOS)
        if embeds is None:
            embeds = prompt_embeds
        if p.get("embeds_url") and not correction:  # this frame's own prompt, with a landmark hint
            from safetensors.torch import load
            r = srv.request("GET", p["embeds_url"])
            r.raise_for_status()
            embeds = load(r.content)["prompt_embeds"].to(prompt_embeds.device)
        n = p["steps"]
        stage = lambda k: tr(f"step {k} of {n}", f"krok {k} z {n}") if k <= n else tr("finishing", "dokončuji")
        self.progress.update(task, completed=1, stage=stage(1))

        stop = threading.Event()

        def keep_claim():
            while not stop.wait(240):
                srv.request("POST", f"/api/heartbeat/{job['lease_id']}", tries=2)

        done = [0, time.time()]  # finished steps, and when the current one began

        def step_done(_pipe, step, _t, kwargs):
            now = time.time()
            took = now - done[1]
            self.step_secs = took if self.step_secs is None else 0.7 * self.step_secs + 0.3 * took
            done[0], done[1] = step + 1, now
            self.progress.update(task, completed=1 + done[0], stage=stage(step + 2))
            return kwargs

        def creep():  # a step takes a while: move the bar along by how long steps have taken here so far
            while not stop.wait(0.25):
                if self.step_secs and done[0] < n:
                    part = min(0.95, (time.time() - done[1]) / self.step_secs)
                    self.progress.update(task, completed=1 + done[0] + part)

        threading.Thread(target=creep, daemon=True).start()

        # the most GPU memory this frame used, reported with the upload so the requirements rest on real cards
        mps = torch.backends.mps.is_available()
        peak = [0]

        def watch_memory():  # Metal has no peak counter, so look often
            while not stop.wait(0.02):
                peak[0] = max(peak[0], torch.mps.driver_allocated_memory())

        if mps:
            threading.Thread(target=watch_memory, daemon=True).start()
        elif torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        threading.Thread(target=keep_claim, daemon=True).start()
        t = time.time()
        try:
            out = pipe(image=render, prompt_embeds=embeds, width=FRAME_PX, height=FRAME_PX,
                       num_inference_steps=p["steps"], guidance_scale=p["guidance"],
                       generator=torch.Generator("cpu").manual_seed(p["seed"]),
                       callback_on_step_end=step_done).images[0]
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if not isinstance(e, torch.OutOfMemoryError) and "out of memory" not in str(e):
                raise
            sys.exit(tr("This computer ran out of graphics memory while painting, so it can't paint the main map. "
                        "It can still make the 3D renders frames are painted from (start again with --render only), "
                        "or paint the GPT version with OpenAI (--edition gpt).",
                        "Tomuto počítači při malování došla grafická paměť, takže hlavní mapu malovat nezvládne. "
                        "Pořád ale může dělat 3D rendery, ze kterých se maluje (spusťte znovu s --render only), "
                        "nebo malovat verzi GPT přes OpenAI (--edition gpt)."))
        finally:
            stop.set()
            if not mps and torch.cuda.is_available():
                peak[0] = torch.cuda.max_memory_reserved()
            if torch.backends.mps.is_available():
                # hand back the memory PyTorch keeps for reuse: each frame needs the same ~16 GB peak anyway,
                # and in between other apps on a 24 GB Mac get it back (the painting is the same either way)
                torch.mps.empty_cache()
        secs = time.time() - t

        self.progress.update(task, completed=n + 1, stage=tr("uploading", "odesílám"))
        buf = io.BytesIO()
        out.save(buf, "WEBP", quality=90, method=6)
        up = srv.request("PUT", f"/api/result/{job['lease_id']}", data=buf.getvalue(), headers={
            "content-type": "image/webp", "x-pipeline": PIPELINE, "x-device": self.device, "x-seconds": f"{secs:.1f}",
            "x-gpu-peak-gb": f"{peak[0] / 2**30:.2f}"})
        self.progress.remove_task(task)
        self.busy = False
        if up.status_code != 200:
            log(tr(f"[warn]![/] The upload of {where} wasn't accepted: {up.json().get('error', up.status_code)}",
                   f"[warn]![/] Obraz {where} nebyl přijat: {up.json().get('error', up.status_code)}"))
            return
        self.seconds += secs
        if correction:
            self.corrected += 1
            log(tr(f"[ok]✓[/] Made a correction of [place]{where}[/]  [dim]{secs:.0f} s · the organiser compares it with the "
                   "painting on the map[/]",
                   f"[ok]✓[/] Hotová oprava [place]{where}[/]  [dim]{secs:.0f} s · organizátor ji porovná s obrazem "
                   "na mapě[/]") if CONSOLE.is_terminal
                else tr(f"made a correction of {job['frame_id']} ({where}) in {secs:.0f} s",
                        f"hotová oprava {job['frame_id']} ({where}) za {secs:.0f} s"))
            return
        self.done += 1
        if CONSOLE.is_terminal:
            link = f"{self.server}/map?f={job['frame_id']}"
            kind = tr("Checked", "Zkontrolováno") if check else tr("Painted", "Namalováno")
            log(f"[ok]✓[/] {kind} [place]{where}[/]  [dim]{secs:.0f} s · #{self.done} · "
                f"[link={link}]{tr('see it on the map', 'na mapě')}[/link][/]")
        else:
            kind = tr("checked", "zkontrolováno") if check else tr("painted", "namalováno")
            log(tr(f"{kind} {job['frame_id']} ({where}) in {secs:.0f} s ({self.done} so far)",
                   f"{kind} {job['frame_id']} ({where}) za {secs:.0f} s (celkem {self.done})"))
        self.check_verdicts()


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            RUN.write_log(e.code)
        raise
    except Exception:
        import traceback
        RUN.write_log(traceback.format_exc())
        raise
    except KeyboardInterrupt:
        log(tr("Stopped. Any frame in progress goes back to the pool after a while.",
               "Zastaveno. Rozdělané políčko se za chvíli vrátí ostatním."))
