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
# ]
# ///
"""Yet Another Tiny Prague painting client: paints map frames for the shared Prague map.

    uv run https://<coordinator>/paint_client.py --name "Your name"

It asks the coordinator for a frame, repaints the 3D render as an illustration on your
GPU (Apple Silicon or NVIDIA), uploads the painting, and repeats until you stop
it with Ctrl+C. The first start downloads about 7.5 GB of model weights.

The first run signs you up under --name (or a random name) and keeps your key in
~/.config/pixel-praha/keys.json, so later runs need no options. To paint under
the same name on several computers, pass the same --token everywhere.
Once, it also offers occasional email updates (press Enter to skip, or pass
--newsletter you@example.com).
--server, --token can also come from PIXEL_PRAHA_URL and PIXEL_PRAHA_TOKEN.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import requests  # noqa: E402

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


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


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
                "(add --forget-key to sign up again under a new name)")
        return saved["token"]
    asking = a.name is None and sys.stdin.isatty()
    if asking:
        print("\nWelcome to Yet Another Tiny Prague! Your name appears on the map's leaderboard next to the frames you paint.")
    name = a.name
    while True:
        if asking:
            name = input("Pick a name (or press Enter for a random one): ").strip()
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
        email = input("Your email (or press Enter to skip): ").strip()
        keys.setdefault(server, {})["news_asked"] = True
        save_keys(keys)
    if not email:
        return
    r = srv.request("POST", "/api/newsletter", json={"email": email, "lang": "en"})
    d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    log(d.get("message") if r.status_code == 200 else f"couldn't sign up for email updates: {d.get('error', r.status_code)}")


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps", platform.machine() + " Mac"
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    sys.exit("No supported GPU found. This needs an Apple Silicon Mac or an NVIDIA GPU; "
             "a CPU would take hours per frame.")


def load_pipeline(device: str):
    import torch
    from diffusers import Flux2KleinPipeline
    log("loading the painting model (the first run downloads ~7.5 GB)…")
    pipe = Flux2KleinPipeline.from_pretrained(MODEL[0], revision=MODEL[1], text_encoder=None, tokenizer=None,
                                              dtype=torch.bfloat16)
    pipe.load_lora_weights(LORA[0], revision=LORA[1], weight_name="pytorch_lora_weights.safetensors")
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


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

    srv = Server(server, get_token(server, a))
    me = srv.request("GET", "/api/me")
    if me.status_code != 200:
        sys.exit(f"The server didn't accept your key: {me.json().get('error', me.status_code)}")
    log(f"painting as {me.json()['name']}")
    offer_newsletter(srv, server, a.newsletter)

    import torch
    from PIL import Image
    from safetensors.torch import load_file

    device, device_name = pick_device()
    CACHE.mkdir(parents=True, exist_ok=True)
    emb_path = CACHE / EMBEDS
    if not emb_path.exists():
        r = srv.request("GET", f"/api/asset/{EMBEDS}")
        r.raise_for_status()
        emb_path.write_bytes(r.content)
    prompt_embeds = load_file(emb_path)["prompt_embeds"].to(device)
    pipe = load_pipeline(device)
    log(f"ready on {device_name}")

    done = 0
    while not a.max_frames or done < a.max_frames:
        r = srv.request("POST", "/api/claim", json={"pipeline": PIPELINE})
        if r.status_code == 204:
            if a.exit_when_done:
                log("no frames left to paint, thank you!")
                return
            log("no frames waiting right now, checking again in a minute")
            time.sleep(60)
            continue
        if r.status_code != 200:
            sys.exit(f"The server refused: {r.json().get('error', r.status_code)}")
        job = r.json()
        p = job["params"]
        if p["pipeline"] != PIPELINE:
            sys.exit("The server paints with a different setup. Please download the latest client.")

        render = Image.open(io.BytesIO(srv.request("GET", job["input_url"]).content)).convert("RGB")
        render = render.resize((FRAME_PX, FRAME_PX), Image.LANCZOS)

        stop = threading.Event()

        def keep_claim():
            while not stop.wait(240):
                srv.request("POST", f"/api/heartbeat/{job['lease_id']}", tries=2)

        threading.Thread(target=keep_claim, daemon=True).start()
        t = time.time()
        try:
            out = pipe(image=render, prompt_embeds=prompt_embeds, width=FRAME_PX, height=FRAME_PX,
                       num_inference_steps=p["steps"], guidance_scale=p["guidance"],
                       generator=torch.Generator("cpu").manual_seed(p["seed"])).images[0]
        finally:
            stop.set()
        secs = time.time() - t

        buf = io.BytesIO()
        out.save(buf, "WEBP", quality=90, method=6)
        up = srv.request("PUT", f"/api/result/{job['lease_id']}", data=buf.getvalue(), headers={
            "content-type": "image/webp", "x-pipeline": PIPELINE, "x-device": device_name, "x-seconds": f"{secs:.1f}"})
        if up.status_code == 200:
            done += 1
            kind = "check of " if job.get("kind") == "check" else ""
            log(f"painted {kind}{job['frame_id']} in {secs:.0f} s ({done} so far)")
        else:
            log(f"upload of {job['frame_id']} wasn't accepted: {up.json().get('error', up.status_code)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("stopped. Any frame in progress goes back to the pool after a while.")
