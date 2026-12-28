#!/usr/bin/env python3
"""Copy of the refresh's working set in a private Cloudflare R2 bucket, so a cloud runner can run the weekly refresh
when this laptop cannot (docs/CLOUD_RUN.md). After each successful refresh auto_refresh.py calls `push`.

    python pipeline/cloud_state.py push [--local-only]   # bundle data/ + understat/ (MANIFEST) and upload it
    python pipeline/cloud_state.py pull <dest>           # download the latest bundle, verify it, unpack into <dest>
    python pipeline/cloud_state.py status                # print the latest bundle's manifest

Layout in the bucket (BUCKET): state/<UTC>/part000 ... (tar.gz split into PART_MB pieces, under wrangler's 300 MiB
object limit), state/<UTC>/manifest.json, and state/latest.json, written last, so a reader never sees a
half-uploaded bundle. The newest KEEP bundles are kept and older ones deleted.
On a cloud runner (env R2_ENDPOINT set) downloads use the AWS CLI against R2's S3 API with a read-only token.
Uploads go through wrangler (its OAuth login, the same one `npm run deploy` uses; log in from a real terminal,
see CLAUDE.md), run from ../xfpl-web where wrangler is installed. Archived forecasts are only copied, never changed.
"""
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from live_model import setting

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT.parent / "xfpl-web"
WORK = ROOT / "data" / "cloud_state"
BUCKET = "xfpl-state"
PART_MB = 95
KEEP = 3

# The working set, measured 2026-12-11 (docs/CLOUD_RUN.md). Directories are taken whole; patterns match file names
# within their directory. A pattern that matches nothing fails the push: the manifest has drifted from the pipeline.
MANIFEST = [
    "understat/",
    "data/raw/fpl_api/", "data/raw/understat_api/", "data/raw/vaastav/", "data/raw/fpl_elite/",
    "data/understat_merged/", "data/understat_clean/", "data/fpl/", "data/crosswalk/",
    "data/ratings/", "data/ratings_eval/", "data/ratings_tmp/d0.001_h0.0005/", "data/interim/",
    "data/ownership/", "data/forecasts/",
    "data/models/xp_model_live_*.pkl", "data/models/availability_live_*.pkl",
    "data/analysis/master.parquet", "data/analysis/scorer_assist_dataset.parquet",
    "data/analysis/minutes_dataset.parquet", "data/analysis/xp_predictions_*.parquet",
    "data/analysis/xp_horizon.parquet", "data/analysis/availability_predictions.parquet",
    "data/analysis/availability_horizon_predictions.parquet", "data/analysis/full_xp/",
    "data/logs/auto_refresh_state.json",
]
if setting()[0][0] != "v1":   # what 49_forecast_v2.py reads besides the above (also before a dated start). v4 runs on the laptop only
    MANIFEST += ["data/models_v2/", "data/raw/football_data/"]
SKIP_NAMES = {".DS_Store", "Thumbs.db"}


def files():
    out = []
    for entry in MANIFEST:
        if entry.endswith("/"):
            d = ROOT / entry
            if not d.is_dir():
                raise SystemExit(f"cloud_state: manifest directory {entry} is missing")
            out += [p for p in d.rglob("*") if p.is_file() and p.name not in SKIP_NAMES and ".restoring" not in p.parts[-2]]
        else:
            d, pat = (ROOT / entry).parent, Path(entry).name
            hits = [p for p in d.iterdir() if p.is_file() and fnmatch.fnmatch(p.name, pat)] if d.is_dir() else []
            if not hits:
                raise SystemExit(f"cloud_state: manifest entry {entry} matches no file")
            out += hits
    return sorted(set(out))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wrangler(*args, timeout=1800):
    """Run wrangler from ../xfpl-web with node directly (no .cmd shims). Returns the CompletedProcess."""
    node = shutil.which("node", path=os.pathsep.join([r"C:\Program Files\nodejs", "/usr/local/bin", "/opt/homebrew/bin",
                                                      os.environ.get("PATH", "")]))
    js = WEB / "node_modules" / "wrangler" / "bin" / "wrangler.js"
    if not node or not js.exists():
        raise SystemExit(f"cloud_state: node or {js} not found")
    return subprocess.run([node, str(js), *args], cwd=WEB, capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")


def r2_put(key, path, content_type="application/octet-stream"):
    r = wrangler("r2", "object", "put", f"{BUCKET}/{key}", "--file", str(path), "--ct", content_type, "--remote")
    if r.returncode:
        raise SystemExit(f"cloud_state: upload of {key} failed:\n{(r.stdout + r.stderr)[-1500:]}")


def r2_get(key, path):
    if os.environ.get("R2_ENDPOINT"):   # cloud runner: R2's S3 API with a read-only token (AWS_* env), via the AWS CLI
        r = subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"s3://{BUCKET}/{key}", str(path),
                            "--endpoint-url", os.environ["R2_ENDPOINT"]], capture_output=True, text=True, timeout=1800)
        if r.returncode or not Path(path).exists():
            raise SystemExit(f"cloud_state: download of {key} failed:\n{(r.stdout + r.stderr)[-1500:]}")
        return
    r = wrangler("r2", "object", "get", f"{BUCKET}/{key}", "--file", str(path), "--remote")
    if r.returncode or not Path(path).exists():
        raise SystemExit(f"cloud_state: download of {key} failed:\n{(r.stdout + r.stderr)[-1500:]}")


def r2_delete(key):
    return wrangler("r2", "object", "delete", f"{BUCKET}/{key}", "--remote").returncode == 0


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def push(local_only=False):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fl = files()
    total = sum(p.stat().st_size for p in fl)
    print(f"cloud_state: {len(fl)} files, {total / 2**20:.0f} MB")
    shutil.rmtree(WORK / "build", ignore_errors=True)
    (WORK / "build").mkdir(parents=True)
    tgz = WORK / "build" / "state.tar.gz"
    with tarfile.open(tgz, "w:gz", compresslevel=6) as tar:
        for p in fl:
            tar.add(p, arcname=p.relative_to(ROOT).as_posix())
    parts, size = [], PART_MB * 2**20
    with open(tgz, "rb") as f:
        for i in range(10_000):
            chunk = f.read(size)
            if not chunk:
                break
            part = WORK / "build" / f"part{i:03d}"
            part.write_bytes(chunk)
            parts.append({"name": part.name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
    state = ROOT / "data" / "logs" / "auto_refresh_state.json"
    forecasts = sorted((ROOT / "data" / "forecasts").glob("forecast_*.json"))
    manifest = {
        "created_utc": stamp, "prefix": f"state/{stamp}/", "xfpl_commit": git_commit(),
        "done_deadline": json.loads(state.read_text()).get("done_deadline") if state.exists() else None,
        "newest_forecast": forecasts[-1].name if forecasts else None,
        "files": len(fl), "bytes_raw": total, "tar_sha256": sha256(tgz), "parts": parts,
    }
    (WORK / "build" / "manifest.json").write_text(json.dumps(manifest, indent=1))
    tgz.unlink()
    print(f"cloud_state: {len(parts)} part(s), {sum(p['bytes'] for p in parts) / 2**20:.0f} MB compressed")
    if local_only:
        print(f"cloud_state: --local-only, bundle left in {WORK / 'build'}")
        return manifest
    for p in parts:
        r2_put(manifest["prefix"] + p["name"], WORK / "build" / p["name"])
    r2_put(manifest["prefix"] + "manifest.json", WORK / "build" / "manifest.json", "application/json")
    r2_put("state/latest.json", WORK / "build" / "manifest.json", "application/json")
    # prune: bundles this machine uploaded, oldest first, beyond the newest KEEP
    log = WORK / "pushed.json"
    pushed = json.loads(log.read_text()) if log.exists() else []
    pushed.append({k: manifest[k] for k in ("created_utc", "prefix")} | {"parts": [p["name"] for p in parts]})
    while len(pushed) > KEEP:
        old = pushed.pop(0)
        for name in old["parts"] + ["manifest.json"]:
            r2_delete(old["prefix"] + name)
    log.write_text(json.dumps(pushed, indent=1))
    shutil.rmtree(WORK / "build", ignore_errors=True)
    print(f"cloud_state: uploaded {manifest['prefix']} (latest)")
    return manifest


def pull(dest):
    dest = Path(dest).resolve()
    tmp = dest / ".cloud_state_download"
    tmp.mkdir(parents=True, exist_ok=True)
    r2_get("state/latest.json", tmp / "manifest.json")
    m = json.loads((tmp / "manifest.json").read_text())
    tgz = tmp / "state.tar.gz"
    with open(tgz, "wb") as out:
        for p in m["parts"]:
            r2_get(m["prefix"] + p["name"], tmp / p["name"])
            data = (tmp / p["name"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != p["sha256"]:
                raise SystemExit(f"cloud_state: {p['name']} checksum mismatch")
            out.write(data)
            (tmp / p["name"]).unlink()
    if sha256(tgz) != m["tar_sha256"]:
        raise SystemExit("cloud_state: bundle checksum mismatch")
    with tarfile.open(tgz, "r:gz") as tar:
        for member in tar.getmembers():   # refuse absolute paths and .. (the bundle is ours, but check anyway)
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise SystemExit(f"cloud_state: unsafe path in bundle: {member.name}")
        tar.extractall(dest)
    shutil.rmtree(tmp)
    print(f"cloud_state: restored {m['files']} files from {m['prefix']} into {dest}")
    return m


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "push":
        push(local_only="--local-only" in sys.argv)
    elif cmd == "pull" and len(sys.argv) > 2:
        pull(sys.argv[2])
    elif cmd == "status":
        tmp = WORK / "status_latest.json"
        WORK.mkdir(parents=True, exist_ok=True)
        r2_get("state/latest.json", tmp)
        print(tmp.read_text())
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
