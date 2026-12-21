"""Show, and only with ``--submit`` create, the Jobs of one committed manifest.

The default prints each Job's target, resources, command scope and output path and
contacts nothing. ``--submit`` first requires the manifest to be committed
unchanged, then creates the Jobs one by one. A Job that needs the gated
H-optimus-1 weights gets its own ``<job-name>-hf`` Secret from the token exported
in ``--hf-token-env``, through ``scripts/preprocessing/hf_job_auth.py``. That
helper needs the ``kubernetes`` package, which the locked environment lacks:

    uv run --frozen --with kubernetes==36.0.3 python -m scripts.ml.submit_prepared_jobs
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from scripts.ml.render_magnification_mask_screen_jobs import CONTEXT, NAMESPACE, ROOT


PREFIX = "mammaprint.rationai.org/"


def load_jobs(path: Path, only: str | None = None) -> list[dict]:
    manifest = json.loads(path.read_bytes())
    jobs = manifest["items"] if manifest.get("kind") == "List" else [manifest]
    if only is not None:
        jobs = [job for job in jobs if job["metadata"]["name"] == only]
    if not jobs:
        raise ValueError("No matching Job in this manifest")
    for job in jobs:
        notes = job["metadata"].get("annotations", {})
        if (
            job["kind"] != "Job"
            or job["metadata"]["namespace"] != NAMESPACE
            or notes.get(PREFIX + "target-context") != CONTEXT
        ):
            raise ValueError(f"Expected Jobs for {CONTEXT}/{NAMESPACE}")
    return jobs


def needs_token(job: dict) -> bool:
    containers = job["spec"]["template"]["spec"]["containers"]
    return any(e["name"] == "HF_TOKEN" for c in containers for e in c["env"])


def describe(job: dict) -> str:
    name, notes = job["metadata"]["name"], job["metadata"]["annotations"]
    container = job["spec"]["template"]["spec"]["containers"][0]
    limits = container["resources"]["limits"]
    lines = [
        name,
        f"  target     {CONTEXT} / {NAMESPACE}",
        "  resources  " + ", ".join(f"{k}={v}" for k, v in limits.items()),
        f"  scope      {notes.get(PREFIX + 'scope')}",
        f"  output     {notes.get(PREFIX + 'output-root')}",
    ]
    if PREFIX + "prerequisite-jobs" in notes:
        lines.append(f"  needs      {notes[PREFIX + 'prerequisite-jobs']}")
    if needs_token(job):
        lines.append(f"  secret     {name}-hf (created from your exported token)")
    return "\n".join(lines)


def require_committed(path: Path) -> None:
    git = ["git", "-C", str(ROOT)]
    tracked = subprocess.run(
        [*git, "ls-files", "--error-unmatch", str(path)], capture_output=True
    )
    clean = subprocess.run([*git, "diff", "--quiet", "HEAD", "--", str(path)])
    if tracked.returncode or clean.returncode:
        raise ValueError("Commit the manifest before submitting it")


def create(job: dict, token_env: str) -> None:
    if needs_token(job):
        from scripts.preprocessing.hf_job_auth import submit_with_local_token

        name = job["metadata"]["name"]
        submit_with_local_token(
            argparse.Namespace(
                job_name=name,
                namespace=NAMESPACE,
                context=CONTEXT,
                hf_secret_name=f"{name}-hf",
                hf_token_env=token_env,
                encoder="h_optimus_1",
            ),
            job,
        )
        return
    subprocess.run(
        ["kubectl", "--context", CONTEXT, "--namespace", NAMESPACE, "create", "-f", "-"],
        input=json.dumps(job),
        text=True,
        check=True,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--job-name", help="Only this Job of the manifest")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--submit", action="store_true", help="Create the Jobs")
    args = parser.parse_args()
    path = args.manifest.resolve()
    try:
        jobs = load_jobs(path, args.job_name)
        print("\n".join(describe(job) for job in jobs))
        if not args.submit:
            print(
                "\nDry run. Nothing was submitted. Add --submit to create these Jobs."
            )
            return
        require_committed(path)
        for job in jobs:
            create(job, args.hf_token_env)
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
