"""Dynamic packaging and delivery of the AgentAI desktop app.

Builds a release with dynamic calendar versioning, packs it with Velopack
(`vpk pack`), and - optionally - publishes the release package to Sonatype
Nexus, raises a Grafana annotation, pushes release metrics to a Prometheus
pushgateway and triggers a Komodo build/deploy.

Infrastructure is configured through environment variables:

    NEXUS_URL, NEXUS_REPO, NEXUS_USER, NEXUS_PASSWORD
    GRAFANA_URL, GRAFANA_TOKEN
    PROM_PUSHGATEWAY
    KOMODO_URL, KOMODO_TOKEN

Usage (from the python/ directory):
    python delivery_packager.py --dry-run
    python delivery_packager.py --publish --annotate --push-metrics --trigger-komodo
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_APP = "AgentAI"
DEFAULT_MAIN_EXE = "AgentAI.exe"
DEFAULT_PACK_DIR = "dist/AgentAI"
DEFAULT_RELEASES_DIR = "releases"
DEFAULT_CHANNEL = "win"
DEFAULT_VPK = "vpk"
DEFAULT_TIMEOUT = 60


# ======================================================================
# Dynamic versioning
# ======================================================================

def git_build_number(repo_dir: Path) -> int:
    """Number of commits on HEAD; 0 when git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-list", "--count", "HEAD"], cwd=str(repo_dir),
            capture_output=True, text=True, timeout=30, check=True)
        return int(out.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def dynamic_version(repo_dir: Path = None, now: datetime = None) -> str:
    """Calendar version YYYY.MM.<build number> computed at packaging time."""
    now = now or datetime.now(timezone.utc)
    build = git_build_number(repo_dir or Path.cwd())
    return f"{now.year}.{now.month}.{build}"


# ======================================================================
# Velopack
# ======================================================================

def build_vpk_command(app_name: str, main_exe: str, pack_dir: str,
                      releases_dir: str, channel: str, version: str,
                      vpk: str = DEFAULT_VPK) -> list:
    """Compose the `vpk pack` command line for Velopack packaging."""
    return [vpk, "pack",
            "--packId", app_name,
            "--mainExe", main_exe,
            "--packDir", pack_dir,
            "--releaseDir", releases_dir,
            "--channel", channel,
            "--packVersion", version,
            "--noPortable"]


def run_vpk(command: list) -> int:
    print("[vpk] " + " ".join(command))
    return subprocess.call(command)


# ======================================================================
# HTTP delivery (Nexus, Grafana, Prometheus, Komodo)
# ======================================================================

def http_request(url: str, method: str = "GET", body: bytes = None,
                 headers: dict = None, auth: tuple = None,
                 timeout: int = DEFAULT_TIMEOUT) -> str:
    request = urllib.request.Request(url, data=body, method=method)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    if auth:
        token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode()
        request.add_header("Authorization", f"Basic {token}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def nexus_asset_path(app_name: str, version: str, channel: str) -> str:
    """Relative path of the Velopack release package inside the repository."""
    return f"{app_name}/{channel}/{app_name}-{channel}-{version}.nupkg"


def publish_to_nexus(package: Path, app_name: str, version: str,
                     channel: str) -> str:
    base = required_env("NEXUS_URL").rstrip("/")
    repo = required_env("NEXUS_REPO")
    url = f"{base}/repository/{repo}/{nexus_asset_path(app_name, version, channel)}"
    body = package.read_bytes()
    return http_request(url, method="PUT", body=body,
                        headers={"Content-Type": "application/octet-stream"},
                        auth=(required_env("NEXUS_USER"),
                              required_env("NEXUS_PASSWORD")))


def grafana_annotate(app_name: str, version: str) -> str:
    base = required_env("GRAFANA_URL").rstrip("/")
    payload = json.dumps({
        "text": f"{app_name} {version} released (Velopack, Nexus)",
        "tags": [app_name.lower(), "release", "velopack"],
    }).encode()
    return http_request(f"{base}/api/annotations", method="POST", body=payload,
                        headers={"Content-Type": "application/json",
                                 "Authorization": f"Bearer {required_env('GRAFANA_TOKEN')}"})


def prometheus_payload(app_name: str, version: str,
                       package_size: int, build_number: int) -> bytes:
    """Metrics in the Prometheus text format for the pushgateway."""
    labels = f'app="{app_name}",version="{version}",channel="release"'
    lines = [
        f"agentai_release_info{{{labels}}} 1",
        f"agentai_release_package_bytes{{{labels}}} {package_size}",
        f"agentai_release_build_number{{{labels}}} {build_number}",
        f"agentai_release_timestamp{{{labels}}} {int(datetime.now(timezone.utc).timestamp())}",
    ]
    return ("\n".join(lines) + "\n").encode()


def push_metrics(app_name: str, version: str, package_size: int,
                 build_number: int) -> str:
    base = required_env("PROM_PUSHGATEWAY").rstrip("/")
    job = f"{app_name.lower()}_release"
    url = f"{base}/metrics/job/{job}/version/{version}"
    return http_request(url, method="PUT",
                        body=prometheus_payload(app_name, version,
                                                package_size, build_number),
                        headers={"Content-Type": "text/plain"})


def trigger_komodo(app_name: str, version: str) -> str:
    base = required_env("KOMODO_URL").rstrip("/")
    payload = json.dumps({"build": {"id": app_name, "version": version}}).encode()
    return http_request(f"{base}/build", method="POST", body=payload,
                        headers={"Content-Type": "application/json",
                                 "Authorization": f"Bearer {required_env('KOMODO_TOKEN')}"})


def required_env(name: str) -> str:
    value = env_get(name)
    if not value:
        raise RuntimeError(f"environment variable {name} is not set")
    return value


def env_get(name: str) -> str:
    return os.environ.get(name, "")


# ======================================================================
# Orchestration
# ======================================================================

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-name", default=DEFAULT_APP)
    parser.add_argument("--main-exe", default=DEFAULT_MAIN_EXE)
    parser.add_argument("--pack-dir", default=DEFAULT_PACK_DIR)
    parser.add_argument("--releases-dir", default=DEFAULT_RELEASES_DIR)
    parser.add_argument("--channel", default=DEFAULT_CHANNEL)
    parser.add_argument("--version", default=None,
                        help="release version; default: dynamic YYYY.MM.<build>")
    parser.add_argument("--vpk", default=DEFAULT_VPK)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--publish", action="store_true",
                        help="upload the release package to Nexus")
    parser.add_argument("--annotate", action="store_true",
                        help="raise a Grafana annotation")
    parser.add_argument("--push-metrics", action="store_true",
                        help="push release metrics to a Prometheus pushgateway")
    parser.add_argument("--trigger-komodo", action="store_true",
                        help="trigger a Komodo build/deploy")
    args = parser.parse_args(argv)

    repo_dir = Path(__file__).resolve().parent.parent
    version = args.version or dynamic_version(repo_dir)
    command = build_vpk_command(args.app_name, args.main_exe, args.pack_dir,
                                args.releases_dir, args.channel, version,
                                args.vpk)
    package = (repo_dir / args.releases_dir /
                f"{args.app_name}-{args.channel}-{version}.nupkg")

    print(f"version:    {version} (dynamic)")
    print(f"pack:       {' '.join(command)}")
    if args.publish:
        print(f"publish:    PUT {env_get('NEXUS_URL') or '$NEXUS_URL'}"
              f"/repository/{env_get('NEXUS_REPO') or '$NEXUS_REPO'}/"
              f"{nexus_asset_path(args.app_name, version, args.channel)}")
    if args.annotate:
        print(f"annotate:   POST {env_get('GRAFANA_URL') or '$GRAFANA_URL'}"
              f"/api/annotations")
    if args.push_metrics:
        print(f"metrics:    PUT {env_get('PROM_PUSHGATEWAY') or '$PROM_PUSHGATEWAY'}"
              f"/metrics/job/{args.app_name.lower()}_release")
    if args.trigger_komodo:
        print(f"komodo:     POST {env_get('KOMODO_URL') or '$KOMODO_URL'}/build")
    if args.dry_run:
        print("[dry-run] no side effects")
        return 0

    if run_vpk(command) != 0:
        print("[error] vpk pack failed", file=sys.stderr)
        return 1
    if not package.is_file():
        print(f"[error] package not found: {package}", file=sys.stderr)
        return 1
    print(f"[ok] package: {package} ({package.stat().st_size} bytes)")

    build_number = git_build_number(repo_dir)
    if args.publish:
        print("[nexus] " + publish_to_nexus(package, args.app_name, version,
                                            args.channel))
    if args.annotate:
        print("[grafana] " + grafana_annotate(args.app_name, version))
    if args.push_metrics:
        print("[prometheus] " + push_metrics(args.app_name, version,
                                             package.stat().st_size,
                                             build_number))
    if args.trigger_komodo:
        print("[komodo] " + trigger_komodo(args.app_name, version))
    print(f"[done] {args.app_name} {version} delivered")
    return 0


if __name__ == "__main__":
    sys.exit(main())
