import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

MAX_RUNTIME_SECONDS = int(11.5 * 3600)
LLAMA_LOG_PATH = "/tmp/llama-server.log"
INPUT_ROOT = pathlib.Path("/kaggle/input")
MODEL_NAME = "gbuzhf/Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF:UD-IQ4_XS-ablit"


def post_ntfy(message: str) -> None:
    """Broadcast a non-sensitive status message to the configured ntfy.sh topic."""
    topic = get_secret("NTFY_TOPIC")
    if not topic:
        return
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}",
        data=message.encode("utf-8"),
        method="POST",
        headers={"User-Agent": "qwen4-kaggle/1.0"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"[ntfy] Posted ({resp.status}): {message}", flush=True)
                return
        except Exception as exc:
            print(f"[ntfy] Attempt {attempt + 1} failed: {type(exc).__name__}", flush=True)
            time.sleep(2)


def get_secret(name: str, default: str = "") -> str:
    """Read a secret from Kaggle UserSecretsClient or environment variables."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient

        val = (UserSecretsClient().get_secret(name) or "").strip()
        if val:
            return val
    except Exception:
        pass
    return default


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run a command with live output and fail loudly on non-zero exit."""
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def drain_stream(stream, url_event: threading.Event, url_holder: list[str]) -> None:
    """Continuously drain process output so pipe buffers never block."""
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for raw_line in iter(stream.readline, ""):
        line = raw_line.rstrip("\n")
        if not url_event.is_set():
            match = pattern.search(line)
            if match:
                url_holder.append(match.group(0))
                url_event.set()
    stream.close()


def find_cached_file(pattern: str) -> pathlib.Path:
    """Locate a single cached file under /kaggle/input matching pattern."""
    matches = sorted(p for p in INPUT_ROOT.rglob(pattern) if p.is_file())
    if not matches:
        raise FileNotFoundError(
            f"No file matching {pattern!r} found under {INPUT_ROOT}"
        )
    return matches[0]


def register_upstream(proxy_url: str, admin_secret: str, upstream_url: str) -> bool:
    """Register the active trycloudflare.com URL with the permanent Cloudflare Worker proxy."""
    if not proxy_url or not admin_secret:
        print("[proxy] CF_PROXY_URL or CF_ADMIN_SECRET not set; skipping registration.", flush=True)
        return False

    endpoint = proxy_url.rstrip("/") + "/_register"
    payload = json.dumps({"upstream": upstream_url}).encode("utf-8")
    for attempt in range(5):
        req = urllib.request.Request(
            endpoint,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Admin-Secret": admin_secret,
                "User-Agent": "qwen4-kaggle/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                print(f"[proxy] Registered upstream ({resp.status})", flush=True)
                return True
        except Exception as exc:
            print(f"[proxy] Register attempt {attempt + 1} failed: {type(exc).__name__}", flush=True)
            time.sleep(3)
    return False


def start_tunnel(cloudflared_bin: pathlib.Path, env: dict[str, str]) -> tuple[subprocess.Popen, str]:
    """Start cloudflared Quick Tunnel and wait up to 120s for its trycloudflare.com URL."""
    tunnel_cmd = [str(cloudflared_bin), "tunnel", "--url", "http://127.0.0.1:8080", "--no-autoupdate"]
    print(f"[cloudflared] Starting: {' '.join(tunnel_cmd)}", flush=True)
    tunnel_proc = subprocess.Popen(
        tunnel_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    url_event = threading.Event()
    url_holder: list[str] = []
    drain_thread = threading.Thread(
        target=drain_stream,
        args=(tunnel_proc.stdout, url_event, url_holder),
        daemon=True,
    )
    drain_thread.start()

    if not url_event.wait(timeout=120):
        tunnel_proc.terminate()
        raise TimeoutError("cloudflared did not emit a trycloudflare.com URL within 120s")
    return tunnel_proc, url_holder[0]


def run_local_smoke_test(api_key: str) -> None:
    """Warm up lazy mmap pages and verify local chat completions before exposing tunnel."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = json.dumps(
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=payload,
        method="POST",
        headers=headers,
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    dt = time.time() - t0
    tps = (data.get("timings") or {}).get("predicted_per_second")
    tps_str = f" ({tps:.1f} tok/s)" if isinstance(tps, (int, float)) else ""
    msg = f"STATUS (ablit): local smoke test ok in {dt:.1f}s{tps_str}"
    print(f"[smoke] {msg}", flush=True)
    post_ntfy(msg)


def main() -> int:
    api_key = get_secret("LLAMA_API_KEY")
    if not api_key:
        raise RuntimeError("Set LLAMA_API_KEY in Kaggle Secrets before starting.")
    start_time = time.time()

    # Clean up any leftover background processes from an interrupted Draft cell
    subprocess.run(["pkill", "-9", "-f", "/tmp/llama-server"], check=False)
    subprocess.run(["pkill", "-9", "-f", "/tmp/cloudflared"], check=False)
    time.sleep(1)

    # 1. Verify Hardware & Disk
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["LLAMA_CACHE"] = "/tmp/llama_cache"
    os.makedirs("/tmp/hf_cache", exist_ok=True)
    os.makedirs("/tmp/llama_cache", exist_ok=True)
    env = os.environ.copy()
    for name in ("CF_ADMIN_SECRET", "CF_PROXY_URL", "LLAMA_API_KEY", "NTFY_TOPIC"):
        env.pop(name, None)

    run_cmd(["nvidia-smi"], env=env)
    run_cmd(["df", "-h", "/tmp", "/kaggle/working"], env=env)

    # Read secrets from Kaggle Secrets (never print secret values)
    cf_proxy_url = get_secret("CF_PROXY_URL")
    cf_admin_secret = get_secret("CF_ADMIN_SECRET")
    # 2. Locate pre-cached binaries and abliterated GGUF model under /kaggle/input
    post_ntfy("STATUS (ablit): locating cached binaries and GGUF under /kaggle/input")
    cached_llama = find_cached_file("llama-server")
    cached_cf = find_cached_file("cloudflared")
    gguf_path = find_cached_file("*UD-IQ4_XS-ablit-00001-of-*.gguf")

    llama_bin = pathlib.Path("/tmp/llama-server")
    cloudflared_bin = pathlib.Path("/tmp/cloudflared")
    shutil.copy2(cached_llama, llama_bin)
    shutil.copy2(cached_cf, cloudflared_bin)
    os.chmod(llama_bin, 0o755)
    os.chmod(cloudflared_bin, 0o755)


    # 3. Launch llama-server directly from cached GGUF (Web UI enabled at /)
    llama_cmd = [
        str(llama_bin),
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-ngl",
        "99",
        "--tensor-split",
        "50,50",
        "--load-mode",
        "none",
        "--lazy-mode",
        "off",
        "-ot",
        "per_layer_token_embd=CPU",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
        "--no-mmproj-offload",
        "-c",
        "131072",
        "-np",
        "1",
        "-fa",
        "on",
        "--temp",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0.0",
    ]
    if api_key:
        llama_cmd.extend(["--api-key", api_key])

    print("[llama-server] Loading Qwen4-35B-A3B (abliterated) eagerly into VRAM + RAM...", flush=True)
    post_ntfy("STATUS (ablit): loading Qwen4-35B-A3B (abliterated) eagerly into VRAM + RAM")
    llama_log = open(LLAMA_LOG_PATH, "w", buffering=1)
    llama_proc = subprocess.Popen(
        llama_cmd,
        stdout=llama_log,
        stderr=subprocess.STDOUT,
        env=env,
    )

    print("[health] Waiting for llama-server on http://127.0.0.1:8080/health ...", flush=True)
    while True:
        if llama_proc.poll() is not None:
            llama_log.flush()
            msg = f"ERROR (ablit): llama-server exited early with code {llama_proc.returncode}"
            print(msg, flush=True)
            post_ntfy(f"ERROR (ablit): llama-server exited with code {llama_proc.returncode}")
            return 1

        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    data = json.loads(body)
                    if data.get("status") == "ok":
                        print(f"[health] Ready: {body}", flush=True)
                        break
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, TimeoutError):
            pass

        time.sleep(5)

    # Warmup / smoke test before opening tunnel
    try:
        run_local_smoke_test(api_key)
    except Exception as exc:
        print(f"[smoke] Warning: local smoke test failed: {type(exc).__name__}", flush=True)

    # 4. Start Tunnel, Register with Permanent Cloudflare Worker Proxy, & Watchdog Loop
    tunnel_proc, tunnel_url = start_tunnel(cloudflared_bin, env)
    registered = register_upstream(cf_proxy_url, cf_admin_secret, tunnel_url)
    if registered:
        post_ntfy(f"READY (ablit): Worker registered (boot {time.time() - start_time:.1f}s)")
    else:
        print(f"[private session] Direct endpoint: {tunnel_url}/v1", flush=True)
        post_ntfy(f"READY_DIRECT (ablit): tunnel active")

    while time.time() - start_time < MAX_RUNTIME_SECONDS:
        if llama_proc.poll() is not None:
            print(f"[monitor] llama-server exited with code {llama_proc.returncode}", flush=True)
            post_ntfy(f"ERROR (ablit): llama-server stopped unexpectedly ({llama_proc.returncode})")
            tunnel_proc.terminate()
            return 1

        if tunnel_proc.poll() is not None:
            print(f"[monitor] cloudflared exited ({tunnel_proc.returncode}); restarting...", flush=True)
            post_ntfy("STATUS (ablit): cloudflared exited; restarting tunnel and re-registering proxy")
            try:
                tunnel_proc, tunnel_url = start_tunnel(cloudflared_bin, env)
                if register_upstream(cf_proxy_url, cf_admin_secret, tunnel_url):
                    post_ntfy(f"RECOVERED (ablit): Worker registered")
                else:
                    print(f"[private session] Direct endpoint: {tunnel_url}/v1", flush=True)
                    post_ntfy(f"RECOVERED_DIRECT (ablit): tunnel active")
            except Exception as exc:
                print(f"[monitor] Tunnel restart failed: {type(exc).__name__}", flush=True)
                post_ntfy(f"ERROR (ablit): tunnel restart failed: {type(exc).__name__}")
                time.sleep(15)
        time.sleep(15)

    print("[monitor] Reached 11.5h runtime cap; shutting down cleanly.", flush=True)
    tunnel_proc.terminate()
    llama_proc.terminate()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        post_ntfy(f"ERROR (ablit): unhandled exception: {type(exc).__name__}")
        raise
