import argparse
import os
import signal
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


def _free_port(port: int) -> None:
    """Kill whatever process is currently listening on *port*, if any."""
    try:
        import psutil
    except ImportError:
        # psutil not available — fall back to lsof/fuser on Linux
        _free_port_fallback(port)
        return

    for conn in psutil.net_connections(kind="inet"):
        if conn.laddr.port == port and conn.status == "LISTEN":
            try:
                proc = psutil.Process(conn.pid)
                print(f"[model-inspect] Stopping previous instance (pid {conn.pid})…")
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            time.sleep(0.4)
            return


def _free_port_fallback(port: int) -> None:
    """Linux-only fallback using /proc to find and kill the port owner."""
    import subprocess
    result = subprocess.run(
        ["lsof", "-ti", f"TCP:{port}", "-s", "TCP:LISTEN"],
        capture_output=True, text=True,
    )
    for pid_str in result.stdout.strip().splitlines():
        try:
            pid = int(pid_str)
            print(f"[model-inspect] Stopping previous instance (pid {pid})…")
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.5)
            # If still alive, force-kill
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        except (ValueError, ProcessLookupError):
            pass


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

    parser = argparse.ArgumentParser(
        prog="model-inspect",
        description="Interactive visual inspector for ML models",
    )
    parser.add_argument(
        "model_path",
        nargs="?",
        default=None,
        help="Path to model file (.pt, .pth, .onnx, .h5, .keras, or SavedModel dir). "
             "Omit to open the UI and load a model via drag-and-drop.",
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=7878,
        help="Port to run the GUI server on (default: 7878)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't auto-open the browser",
    )
    parser.add_argument(
        "--input-shape",
        metavar="N,C,H,W",
        default=None,
        help="Override model input shape, e.g. 1,3,640,640 (auto-detected by default)",
    )
    args = parser.parse_args()

    if args.model_path is not None:
        model_path = Path(args.model_path).resolve()
        if not model_path.exists():
            print(f"[model-inspect] Error: '{model_path}' does not exist.", file=sys.stderr)
            sys.exit(1)
        os.environ["MODEL_INSPECTOR_PATH"] = str(model_path)
        model_display = model_path.name
    else:
        model_display = "(none — use drag-and-drop in the UI)"

    if args.input_shape is not None:
        os.environ["MODEL_INSPECTOR_INPUT_SHAPE"] = args.input_shape

    # Auto-kill any previous instance on this port
    if _port_in_use(args.port):
        _free_port(args.port)
        # Wait briefly for the socket to be released
        for _ in range(10):
            if not _port_in_use(args.port):
                break
            time.sleep(0.3)

    url = f"http://localhost:{args.port}"

    if not args.no_browser:
        def _open():
            time.sleep(2.5)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    print(f"\n  Model Inspector")
    print(f"  ───────────────────────────────")
    print(f"  Model : {model_display}")
    print(f"  URL   : {url}")
    print(f"  Press Ctrl+C to stop\n")

    import uvicorn
    uvicorn.run(
        "model_inspector.app:app",
        host="0.0.0.0",
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
