# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "diffusers>=0.37",
#   "transformers",
#   "accelerate",
#   "peft",
#   "safetensors",
#   "pillow",
#   "requests",
#   "huggingface_hub",
#   "rich>=13",
# ]
# ///
"""Yet Another Tiny Prague painting client: paints map frames for the shared Prague map.

    uv run https://<coordinator>/paint_client.py --name "Your name"

It asks the coordinator for a frame, repaints the 3D render as an illustration on your
GPU (Apple Silicon or NVIDIA), uploads the painting, and repeats until you stop
it with Ctrl+C. The first start downloads about 7.5 GB of model weights. In a terminal it
shows a live status line and a summary every 10 frames; piped into a log, it writes plain lines.

The first run signs you up under --name (or a random name) and keeps your key in
~/.config/pixel-praha/keys.json, so later runs need no options. To paint under
the same name on several computers, pass the same --token everywhere. --rename "New name"
changes your name later; your frames and place on the leaderboard stay yours.
Once, it also offers occasional email updates (press Enter to skip, or pass
--newsletter you@example.com).
--server, --token can also come from PIXEL_PRAHA_URL and PIXEL_PRAHA_TOKEN.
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

# Everyone must paint with exactly this setup, or neighbouring frames won't match.
PIPELINE = "flux2-klein-4b-distilled+mndf-pixel-flux2-klein-4b@4d7e3b8"
MODEL = ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294")
LORA = ("handful/mndf-pixel-flux2-klein-4b", "4d7e3b8f52f2d3ec59b36d0d8d8ba402354a2702")
TEXT_MODEL = ("black-forest-labs/FLUX.2-klein-base-4B", "a3b4f4849157f664bdbc776fd7453c2783562f4d")
PROMPT = ("Repaint this 3D map render as mndfstyle isometric pixel-art map, "
          "keeping every road, building and tree in place")
EMBEDS = "prompt_embeds.safetensors"
DEFAULT_SERVER = None  # filled in by the coordinator when it serves this script
KEYS = Path.home() / ".config" / "pixel-praha" / "keys.json"
CACHE = Path.home() / ".cache" / "pixel-praha"
FRAME_PX = 1024


CONSOLE = Console(highlight=False)
SUMMARY_EVERY = 10


def log(msg: str) -> None:
    """A timestamped line; in a terminal it prints above the live status line."""
    if CONSOLE.is_terminal:
        CONSOLE.print(f"[dim]{time.strftime('%H:%M')}[/]  {msg}")
    else:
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
        log("Stopping as soon as the current step is done. Press Ctrl+C again to quit right away.")
        _thread.interrupt_main()
        signal.sigwait({signal.SIGINT})
        log("Quit. Any frame in progress goes back to the pool after a while.")
        os._exit(130)

    threading.Thread(target=wait, daemon=True, name="ctrl-c").start()


def num(n: float) -> str:
    return f"{n:,.0f}"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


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
        looking = self.COMPASS[round(heading / 90) % 4 * 2]
        cx, cy = c.get("centre", {}).get("xy", (0, 0))
        name = c.get("centre", {}).get("name", "the centre")
        dx, dy = east - cx, north - cy
        km = math.hypot(dx, dy) / 1000
        if km < 0.35:
            where = f"at {name}"
        else:
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            where = f"{km:.1f} km {self.COMPASS[round(bearing / 45) % 8]} of {name}"
        return f"{where}, looking {looking}"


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
                log(f"server error {r.status_code}, retrying")
            except requests.RequestException as e:
                log(f"can't reach the server ({e.__class__.__name__}), retrying")
            time.sleep(min(300, 5 * 2 ** k))
        sys.exit("Giving up: the server isn't answering.")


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
            log(f"this computer already paints as {saved['name']}; ignoring --name "
                f'(to change the name, use --rename "{a.name}")')
        return saved["token"]
    asking = a.name is None and sys.stdin.isatty()
    if asking:
        print("\nWelcome to Yet Another Tiny Prague! Your name appears on the map's leaderboard next to the frames you paint.")
    name = a.name
    while True:
        if asking:
            name = ask("Pick a name (or press Enter for a random one): ")
        r = Server(server, "").request("POST", "/api/register", json={"name": name or ""})
        if r.status_code == 200:
            break
        problem = r.json().get("error", r.status_code)
        if not asking or r.status_code == 429:
            sys.exit(f"Couldn't sign you up: {problem}")
        print(problem)
    d = r.json()
    save_key(server, d["name"], d["token"])
    log(f"signed up as {d['name']}; your key is saved in {KEYS}")
    log(f"to paint under the same name on another computer, run it there with --token {d['token']}")
    return d["token"]


def offer_newsletter(srv: Server, server: str, email: str | None) -> None:
    """Sign up for email updates with --newsletter, or ask once per server when run from a terminal."""
    keys = load_keys()
    if not email and (keys.get(server, {}).get("news_asked") or not sys.stdin.isatty()):
        return
    r = srv.request("GET", "/api/newsletter", tries=2)
    if r.status_code != 200 or not r.json().get("enabled"):
        if email:
            log("email updates aren't available yet; skipping --newsletter")
        return
    if not email:
        print("\nWould you like an occasional email about how the map is going? A few a year; "
              "you can unsubscribe from any of them.")
        email = ask("Your email (or press Enter to skip): ")
        keys.setdefault(server, {})["news_asked"] = True
        save_keys(keys)
    if not email:
        return
    r = srv.request("POST", "/api/newsletter", json={"email": email, "lang": "en"})
    d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    log(d.get("message") if r.status_code == 200 else f"couldn't sign up for email updates: {d.get('error', r.status_code)}")


def rename(srv: Server, server: str, name: str) -> None:
    r = srv.request("POST", "/api/me/name", json={"name": name, "lang": "en"})
    d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code == 404:
        sys.exit("This server can't change names yet.")
    if r.status_code != 200:
        sys.exit(f"Couldn't change your name: {d.get('error', r.status_code)}")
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
        return "cuda", torch.cuda.get_device_name(0)
    sys.exit("No supported GPU found. This needs an Apple Silicon Mac or an NVIDIA GPU; "
             "a CPU would take hours per frame.")


def model_downloaded() -> bool:
    from huggingface_hub import snapshot_download
    try:
        # only the parts this client loads; the text encoder is never downloaded
        snapshot_download(MODEL[0], revision=MODEL[1], local_files_only=True,
                          allow_patterns=["model_index.json", "transformer/*", "vae/*", "scheduler/*"])
        snapshot_download(LORA[0], revision=LORA[1], local_files_only=True)
        return True
    except Exception:  # anything missing means the first start's download is still to come
        return False


def load_pipeline(device: str):
    import torch
    from diffusers import Flux2KleinPipeline

    def load():
        pipe = Flux2KleinPipeline.from_pretrained(MODEL[0], revision=MODEL[1], text_encoder=None, tokenizer=None,
                                                  dtype=torch.bfloat16)
        pipe.load_lora_weights(LORA[0], revision=LORA[1], weight_name="pytorch_lora_weights.safetensors")
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    if not model_downloaded():
        # the download shows its own progress bars
        log("Downloading the painting model, about 7.5 GB. This happens only on the first start.")
        return load()
    if not CONSOLE.is_terminal:
        log("loading the painting model…")
        return load()
    with CONSOLE.status("Loading the painting model…", spinner="dots"):
        return load()


def export_prompt_embeds(out: str) -> None:
    """Admin only: encode the prompt once so clients never need the 8 GB text encoder."""
    import torch
    from diffusers import Flux2KleinPipeline
    from safetensors.torch import save_file
    device, _ = pick_device()
    enc = Flux2KleinPipeline.from_pretrained(TEXT_MODEL[0], revision=TEXT_MODEL[1], transformer=None, vae=None,
                                             dtype=torch.bfloat16)
    enc.text_encoder.to(device)
    with torch.no_grad():
        pe, _ = enc.encode_prompt(PROMPT, device=device)
    save_file({"prompt_embeds": pe.cpu().contiguous()}, out, metadata={"prompt": PROMPT, "pipeline": PIPELINE})
    print(f"wrote {out} {tuple(pe.shape)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paint frames for the Yet Another Tiny Prague map.")
    ap.add_argument("--server", default=os.environ.get("PIXEL_PRAHA_URL") or DEFAULT_SERVER)
    ap.add_argument("--name", help="the name shown on the map's leaderboard (first run only; asked for if left out, "
                         "or a random one when not run from a terminal)")
    ap.add_argument("--token", default=os.environ.get("PIXEL_PRAHA_TOKEN"), help="an existing key, e.g. from the website")
    ap.add_argument("--newsletter", metavar="EMAIL", help="also sign up for occasional email updates about the map "
                         "(you'll get an email to confirm first)")
    ap.add_argument("--rename", metavar="NAME", help="change the name you paint under; your frames and place on "
                         "the leaderboard stay yours")
    ap.add_argument("--forget-key", action="store_true", help="sign up again instead of using the saved key")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = keep going)")
    ap.add_argument("--exit-when-done", action="store_true", help="stop when there is no work left instead of waiting")
    ap.add_argument("--export-prompt-embeds", metavar="FILE", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.export_prompt_embeds:
        return export_prompt_embeds(a.export_prompt_embeds)
    if not a.server:
        ap.error("--server is required (or download the client from the map's website, which fills it in)")
    server = a.server.rstrip("/")

    if a.rename and not a.token and not a.forget_key and not (load_keys().get(server) or {}).get("token"):
        a.name = a.rename  # not signed up yet: just sign up under that name
        a.rename = None
    srv = Server(server, get_token(server, a))
    me = srv.request("GET", "/api/me")
    if me.status_code != 200:
        sys.exit(f"The server didn't accept your key: {me.json().get('error', me.status_code)}")
    if a.rename:
        rename(srv, server, a.rename)
        me = srv.request("GET", "/api/me")
    offer_newsletter(srv, server, a.newsletter)
    watch_ctrl_c()  # after the questions above, which need Ctrl+C to work as usual

    from diffusers.utils import logging as dlog
    dlog.set_verbosity_error()
    dlog.disable_progress_bar()
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    device, device_name = pick_device()
    session = Session(srv, server, me.json(), device_name)
    session.header()
    CACHE.mkdir(parents=True, exist_ok=True)
    emb_path = CACHE / EMBEDS
    if not emb_path.exists():
        r = srv.request("GET", f"/api/asset/{EMBEDS}")
        r.raise_for_status()
        emb_path.write_bytes(r.content)
    prompt_embeds = load_file(emb_path)["prompt_embeds"].to(device)
    t = time.time()
    pipe = load_pipeline(device)
    log(f"[green]✓[/] Painting model ready on {device_name} ({duration(time.time() - t)})"
        if CONSOLE.is_terminal else f"ready on {device_name}")

    try:
        session.run(pipe, prompt_embeds, a.max_frames, a.exit_when_done, torch, Image)
    except KeyboardInterrupt:
        session.stopped()
        return
    session.summary(final=True)


class Session:
    """The painting loop and everything it tells the volunteer."""

    def __init__(self, srv: Server, server: str, me: dict, device_name: str):
        self.srv, self.server, self.me, self.device = srv, server, me, device_name
        self.places = Places(srv)
        self.done, self.seconds, self.started = 0, 0.0, time.time()
        self.progress = None
        self.busy = False

    # ---------------------------------------------------------------- numbers
    def city(self) -> str | None:
        try:
            o = self.srv.request("GET", "/api/overview", tries=2).json()
            pct = 100 * o["accepted"] / o["total"] if o["total"] else 0
            return f"{num(o['accepted'])} of {num(o['total'])} frames painted ({pct:.2f}%)"
        except (ValueError, KeyError):
            return None

    def you(self) -> str:
        m = self.me
        if not m.get("accepted"):
            return "no frames on the map yet"
        rank = f", {ordinal(m['rank'])} of {num(m['painters'])} painters" if m.get("rank") else ""
        return f"{num(m['accepted'])} frames on the map{rank}"

    def check_verdicts(self) -> None:
        """Tell the volunteer when the reviewer has checked their earlier paintings."""
        r = self.srv.request("GET", "/api/me", tries=2)
        if r.status_code != 200:
            return
        new = r.json()
        passed = new.get("accepted", 0) - self.me.get("accepted", 0)
        failed = new.get("rejected", 0) - self.me.get("rejected", 0)
        self.me = new
        if passed > 0:
            log(f"[green]✓[/] {'Your painting' if passed == 1 else f'{passed} of your paintings'} passed the check "
                f"and {'is' if passed == 1 else 'are'} on the map now")
        if failed > 0:
            log(f"[yellow]![/] {'A painting' if failed == 1 else f'{failed} paintings'} didn't pass the automatic check "
                "and will be painted again. If this keeps happening, please update the client.")

    # ---------------------------------------------------------------- output
    def header(self) -> None:
        city = self.city()
        if not CONSOLE.is_terminal:
            log(f"painting as {self.me['name']} on {self.device}" + (f"; the city so far: {city}" if city else ""))
            return
        lines = [f"Painting as [bold]{self.me['name']}[/] on {self.device}",
                 f"You: {self.you()}"]
        if self.me.get("random_name"):
            lines.append('[dim]Want your own name? Start with [/]--rename "Your name"[dim] once; your frames stay yours.[/]')
        if city:
            lines.append(f"The city so far: {city}")
        lines.append(f"[dim]See the map at {self.server}/map · stop any time with Ctrl+C[/]")
        CONSOLE.print(Panel("\n".join(lines), title="[bold]Yet Another Tiny Prague[/]", title_align="left",
                            border_style="dim", expand=False, padding=(0, 2)))

    def summary(self, final: bool = False) -> None:
        if not self.done:
            return
        each = self.seconds / self.done
        city = self.city()
        if not CONSOLE.is_terminal:
            log(f"this session: {self.done} {'frame' if self.done == 1 else 'frames'}, {each:.0f} s each; "
                f"you: {self.you()}" + (f"; city: {city}" if city else ""))
            return
        title = "This session" if final else f"After {self.done} frames"
        lines = [f"[bold]{num(self.done)}[/] {'frame' if self.done == 1 else 'frames'} in "
                 f"{duration(time.time() - self.started)}, about {each:.0f} s each",
                 f"You: {self.you()}"]
        if city:
            lines.append(f"The city: {city}")
        CONSOLE.print(Panel("\n".join(lines), title=title, title_align="left", border_style="dim",
                            expand=False, padding=(0, 2)))

    def stopped(self) -> None:
        if self.progress:
            self.progress.stop()
        if self.busy:
            log("Stopped. The frame you were painting goes back to the pool after a while.")
        else:
            log("Stopped.")
        self.summary(final=True)
        if self.done:
            log("Thank you for painting!" + ("" if not CONSOLE.is_terminal else " The same command starts again later."))

    # ---------------------------------------------------------------- the loop
    def run(self, pipe, prompt_embeds, max_frames: int, exit_when_done: bool, torch, Image) -> None:
        tty = CONSOLE.is_terminal
        self.progress = Progress(SpinnerColumn(style="cyan"), TextColumn("{task.description}"),
                                 BarColumn(bar_width=24), TextColumn("{task.fields[stage]}", style="dim"),
                                 TimeElapsedColumn(), console=CONSOLE, transient=True, disable=not tty)
        with self.progress:
            while not max_frames or self.done < max_frames:
                r = self.srv.request("POST", "/api/claim", json={"pipeline": PIPELINE})
                if r.status_code == 204:
                    if exit_when_done:
                        log("No frames are left to paint. Thank you!")
                        return
                    self.wait()
                    continue
                if r.status_code != 200:
                    sys.exit(f"The server refused: {r.json().get('error', r.status_code)}")
                self.paint(r.json(), pipe, prompt_embeds, torch, Image)
                if self.done % SUMMARY_EVERY == 0:
                    self.summary()

    def wait(self) -> None:
        if not CONSOLE.is_terminal:
            log("no frames waiting right now, checking again in a minute")
            time.sleep(60)
            return
        task = self.progress.add_task("No frames are waiting right now", total=None, stage="checking again in a minute")
        for left in range(60, 0, -1):
            self.progress.update(task, stage=f"checking again in {left} s")
            time.sleep(1)
        self.progress.remove_task(task)

    def paint(self, job: dict, pipe, prompt_embeds, torch, Image) -> None:
        srv, p = self.srv, job["params"]
        if p["pipeline"] != PIPELINE:
            sys.exit("The server paints with a different setup. Please download the latest client.")
        check = job.get("kind") == "check"
        where = self.places.describe(job["frame_id"])
        what = ("Repainting a finished frame as a check" if check else "Painting") + f" · {where}"
        task = self.progress.add_task(what, total=p["steps"] + 2, stage="fetching the 3D render")
        self.busy = True

        render = Image.open(io.BytesIO(srv.request("GET", job["input_url"]).content)).convert("RGB")
        render = render.resize((FRAME_PX, FRAME_PX), Image.LANCZOS)
        self.progress.update(task, advance=1, stage=f"step 1 of {p['steps']}")

        stop = threading.Event()

        def keep_claim():
            while not stop.wait(240):
                srv.request("POST", f"/api/heartbeat/{job['lease_id']}", tries=2)

        def step_done(_pipe, step, _t, kwargs):
            nxt = step + 2
            self.progress.update(task, advance=1, stage=f"step {nxt} of {p['steps']}" if nxt <= p["steps"] else "finishing")
            return kwargs

        threading.Thread(target=keep_claim, daemon=True).start()
        t = time.time()
        try:
            out = pipe(image=render, prompt_embeds=prompt_embeds, width=FRAME_PX, height=FRAME_PX,
                       num_inference_steps=p["steps"], guidance_scale=p["guidance"],
                       generator=torch.Generator("cpu").manual_seed(p["seed"]),
                       callback_on_step_end=step_done).images[0]
        finally:
            stop.set()
        secs = time.time() - t

        self.progress.update(task, stage="uploading")
        buf = io.BytesIO()
        out.save(buf, "WEBP", quality=90, method=6)
        up = srv.request("PUT", f"/api/result/{job['lease_id']}", data=buf.getvalue(), headers={
            "content-type": "image/webp", "x-pipeline": PIPELINE, "x-device": self.device, "x-seconds": f"{secs:.1f}"})
        self.progress.remove_task(task)
        self.busy = False
        if up.status_code != 200:
            log(f"[yellow]![/] The upload of {where} wasn't accepted: {up.json().get('error', up.status_code)}")
            return
        self.done += 1
        self.seconds += secs
        if CONSOLE.is_terminal:
            link = f"{self.server}/map?f={job['frame_id']}"
            kind = "Checked" if check else "Painted"
            log(f"[green]✓[/] {kind} {where}  [dim]{secs:.0f} s · #{self.done} · [link={link}]see it on the map[/link][/]")
        else:
            log(f"{'checked' if check else 'painted'} {job['frame_id']} ({where}) in {secs:.0f} s ({self.done} so far)")
        self.check_verdicts()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Stopped. Any frame in progress goes back to the pool after a while.")
