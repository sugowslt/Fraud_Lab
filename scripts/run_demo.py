"""Install local Python dependencies and run the demo services."""

import argparse
import json
import os
import subprocess
import sys
import time
import venv
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from release_assets import verify_contextual_report, verify_graph_report, verify_report_versions, verify_window_report, verify_window_hybrid_report


ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
GRADLE = ROOT / "server" / ("gradlew.bat" if os.name == "nt" else "gradlew")


def stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def wait_for_model(process, port, *, card=False):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Model service on port {port} exited with code {process.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                health = json.load(response)
                if response.status == 200 and health.get("phase" if card else "status") == ("ready" if card else "ok"):
                    return
        except (URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Model service on port {port} did not become ready within 30 seconds")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--web-port", type=int, default=8080)
    parser.add_argument("--model-port", type=int, default=8001)
    parser.add_argument("--card-model-port", type=int, default=18081)
    parser.add_argument("--card-seed-manifest", type=Path, help="Enable card TabM with a local reference manifest and a separate demo database")
    parser.add_argument("--card-alert-threshold", help="Override the card TabM alert threshold for new decisions")
    parser.add_argument("--bank-alert-threshold", help="Override the contextual bank alert threshold for new decisions")
    parser.add_argument("--experimental-bank-v2", action="store_true", help="Enable graph-context research candidate; this does not certify release readiness")
    parser.add_argument("--preview", action="store_true", help="Enable dataset replay using a separate persistent local preview ledger")
    parser.add_argument("--skip-install", action="store_true", help="Use the existing virtual environment without contacting pip")
    parser.add_argument("--offline", action="store_true", help="Use cached Gradle dependencies only")
    args = parser.parse_args()
    if args.card_seed_manifest is not None:
        args.card_seed_manifest = args.card_seed_manifest.resolve(strict=True)
        if len({args.web_port, args.model_port, args.card_model_port}) != 3:
            parser.error("web, base model and card model ports must be distinct")
    if args.preview:
        args.experimental_bank_v2 = True
    for required in (
        ROOT / "models" / "card_baseline.skops",
        ROOT / "models" / "bank_baseline.skops",
        ROOT / "models" / "bank_contextual_v1.skops",
        ROOT / "reports" / "card_baseline.json",
        ROOT / "reports" / "bank_baseline.json",
        ROOT / "reports" / "bank_contextual_v1.json",
        ROOT / "reports" / "card_baseline_audit.json",
        ROOT / "reports" / "bank_baseline_audit.json",
        ROOT / "reports" / "threshold_tradeoff.json",
        ROOT / "reports" / "demo_transactions.json",
        ROOT / "reports" / "bank_demo_transactions.json",
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Required demo file is missing: {required}")
    verify_report_versions()
    verify_contextual_report()
    graph_files = [ROOT / "models" / "bank_contextual_v2_candidate.skops", ROOT / "reports" / "bank_contextual_v2_candidate.json"]
    if any(path.exists() for path in graph_files) or args.experimental_bank_v2:
        verify_graph_report()
    window_files = [ROOT / "models" / "bank_closed_window.skops", ROOT / "reports" / "bank_closed_window.json"]
    if any(path.exists() for path in window_files) or args.experimental_bank_v2:
        verify_window_report()
    if any((ROOT / path).exists() for path in ("models/bank_concurrent_specialist.skops", "reports/bank_closed_window_hybrid.json")):
        verify_window_hybrid_report()
    if not PYTHON.is_file():
        if args.skip_install:
            raise FileNotFoundError("--skip-install requires an existing .venv; run without it for initial setup")
        venv.create(VENV, with_pip=True)
    if not args.skip_install:
        dependency_file = "requirements-preview.txt" if args.preview else "requirements.txt"
        subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / dependency_file)], check=True)
    subprocess.run([str(PYTHON), str(ROOT / "scripts" / "check_release.py")], check=True)
    model = None
    card_model = None
    server = None
    try:
        model = subprocess.Popen(
            [str(PYTHON), str(ROOT / "scripts" / "serve_model.py"), "--port", str(args.model_port)],
            cwd=ROOT,
            env={**os.environ, "FRAUD_DASHBOARD_PREVIEW": "true" if args.preview else "false"},
        )
        wait_for_model(model, args.model_port)
        environment = os.environ.copy()
        environment["SERVER_PORT"] = str(args.web_port)
        environment["FRAUD_MODEL_URL"] = f"http://127.0.0.1:{args.model_port}"
        if args.card_alert_threshold is not None:
            environment["FRAUD_ALERT_CARD_THRESHOLD"] = args.card_alert_threshold
        if args.bank_alert_threshold is not None:
            environment["FRAUD_ALERT_BANK_THRESHOLD"] = args.bank_alert_threshold
        if args.experimental_bank_v2:
            environment["FRAUD_BANK_V2_CANDIDATE_ENABLED"] = "true"
        if args.preview:
            environment["FRAUD_DASHBOARD_PREVIEW"] = "true"
            environment["SPRING_DATASOURCE_URL"] = "jdbc:h2:file:./runtime/dashboard-preview;DB_CLOSE_ON_EXIT=FALSE"
        if args.card_seed_manifest is not None:
            card_model = subprocess.Popen(
                [str(PYTHON), "-B", str(ROOT / "scripts" / "serve_card_fiveclass.py"), "--port", str(args.card_model_port)],
                cwd=ROOT,
            )
            wait_for_model(card_model, args.card_model_port, card=True)
            environment["FRAUD_CARD_FIVECLASS_ENABLED"] = "true"
            environment["FRAUD_CARD_FIVECLASS_MODEL_URL"] = f"http://127.0.0.1:{args.card_model_port}"
            environment["FRAUD_CARD_CALENDAR_SEED_MANIFEST"] = str(args.card_seed_manifest)
            environment["SPRING_DATASOURCE_URL"] = "jdbc:h2:file:./runtime/dashboard-integrated;DB_CLOSE_ON_EXIT=FALSE"
        print(f"Open http://127.0.0.1:{args.web_port}/dashboard-preview.html when Spring Boot is ready.", flush=True)
        command = [str(GRADLE), "--offline", "bootRun"] if args.offline else [str(GRADLE), "bootRun"]
        server = subprocess.Popen(command, cwd=ROOT / "server", env=environment)
        return server.wait()
    finally:
        stop(server)
        stop(card_model)
        stop(model)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
