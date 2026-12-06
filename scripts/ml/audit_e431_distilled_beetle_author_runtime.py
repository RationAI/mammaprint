"""Verify an isolated, synthetic-only copy of the exact BEETLE author CPU graph."""

import argparse
import email
import hashlib
import http.client
import importlib
import importlib.machinery
import importlib.metadata
import json
import logging
import os
import platform
import shutil
import stat
import sys
import time
import types
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

from scripts.ml.audit_e427_distilled_beetle_cpu import peak_rss_bytes, synthetic_rgb
from scripts.ml.stage_e427_distilled_beetle_weight import header, stream_exact


LOCK_SHA = "4e931a1742ba79175d9bd413aa90ce08e2a1696faa9d8ce848411c5dcec4fb1c"
WHEEL_HOST = "files.pythonhosted.org"
MODEL_KEY = "segformerb5_distilled_BEETLE_1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_lock(path):
    require(
        not path.is_symlink() and sha(path) == LOCK_SHA, "E431 reviewed lock changed"
    )
    return json.loads(path.read_bytes())


def private_root(path):
    meta = path.stat(follow_symlinks=False)
    require(
        stat.S_ISDIR(meta.st_mode)
        and stat.S_IMODE(meta.st_mode) == 0o700
        and meta.st_uid == os.getuid(),
        "Expected an owner-only E431 scratch directory",
    )


def output(path, row):
    with path.open("x") as stream:
        stream.write(json.dumps(row, indent=2, sort_keys=True, allow_nan=False) + "\n")


def verify_source(root, lock):
    result = {}
    for name, blob in lock["author_source"]["source_git_blobs"].items():
        path = root / "author-source" / name
        require(
            not path.is_symlink() and path.is_file(),
            "Pinned author source is unavailable",
        )
        body = path.read_bytes()
        git_blob = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
        require(git_blob == blob, "Pinned author Git source blob changed")
        result[name] = {
            "git_blob_sha1": blob,
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    return result


def verify_platform(lock):
    base = lock["base_runtime"]
    require(
        platform.python_implementation() == "CPython"
        and platform.python_version() == base["python"]
        and f"{os.uname().sysname} {os.uname().release}" == base["kernel"]
        and platform.mac_ver()[0] == base["macos"]
        and platform.machine() == base["machine"],
        "Repo ARM64 Python or macOS identity changed",
    )
    for name, expected in base["repo_distributions"].items():
        require(
            importlib.metadata.version(name) == expected,
            f"Base version changed: {name}",
        )
    tags = set(sys_tags())
    seen = set()
    for row in lock["wheels"]:
        name, version, _, wheel_tags = parse_wheel_filename(row["filename"])
        url = urlsplit(row["url"])
        require(
            name == row["project"]
            and str(version) == row["version"]
            and bool(tags.intersection(wheel_tags))
            and url.scheme == "https"
            and url.netloc == WHEEL_HOST
            and not url.query
            and not url.fragment
            and url.path.startswith("/packages/")
            and url.path.rsplit("/", 1)[-1] == row["filename"]
            and name not in seen,
            "Nonmatching exact candidate wheel tag, version or URL",
        )
        seen.add(name)
    require(
        len(seen) == 8
        and sum(row["bytes"] for row in lock["wheels"])
        == lock["whole_wheel_request_max_bytes"],
        "Wheel-only byte budget changed",
    )


def gate_wheel_headers(response, row):
    media = header(response, "content-type")
    require(
        response.status == 200
        and header(response, "content-length") == str(row["bytes"])
        and header(response, "content-encoding") in (None, "identity")
        and header(response, "transfer-encoding") is None
        and header(response, "content-range") is None
        and header(response, "location") is None
        and media is not None
        and media.split(";", 1)[0].lower() == "application/octet-stream"
        and header(response, "x-pypi-file-project") == row["project"]
        and header(response, "x-pypi-file-version") == row["version"]
        and header(response, "x-pypi-file-package-type") == "bdist_wheel",
        "PyPI wheel status, hash-bound object identity, type or framing differs",
    )


def fetch_wheels(root, lock):
    wheel_dir = root / "wheels"
    wheel_dir.mkdir(mode=0o700, exist_ok=False)
    verified = []
    attempts = 0
    try:
        for row in lock["wheels"]:
            attempts += 1
            path = wheel_dir / row["filename"]
            partial = path.with_suffix(".partial")
            connection = http.client.HTTPSConnection(WHEEL_HOST, timeout=30)
            try:
                connection.request(
                    "GET",
                    urlsplit(row["url"]).path,
                    headers={
                        "Accept": "application/octet-stream",
                        "Accept-Encoding": "identity",
                        "Connection": "close",
                    },
                )
                response = connection.getresponse()
                gate_wheel_headers(response, row)
                with partial.open("xb") as stream:
                    stream_exact(response, stream, row["bytes"], row["sha256"])
                    stream.flush()
                    os.fsync(stream.fileno())
                partial.rename(path)
            finally:
                connection.close()
                if partial.exists():
                    partial.unlink()
            verified.append(row["filename"])
    except (OSError, ValueError, http.client.HTTPException, KeyboardInterrupt):
        output(
            root / "wheel-transfer-terminal.json",
            {"attempted": attempts, "verified": verified},
        )
        raise ValueError("Exact bounded wheel sequence stopped without retry") from None
    output(
        root / "wheel-transfer-verified.json",
        {
            "lock_sha256": LOCK_SHA,
            "verified_wheel_filenames": verified,
            "verified_body_bytes": lock["whole_wheel_request_max_bytes"],
        },
    )


def wheel_structure(archive, row):
    members = archive.infolist()
    paths = [entry.filename for entry in members]
    require(len(paths) == len(set(paths)), "Duplicate paths in verified wheel")
    for entry in members:
        file = PurePosixPath(entry.filename)
        raw_parts = entry.filename.rstrip("/").split("/")
        kind = stat.S_IFMT(entry.external_attr >> 16)
        require(
            raw_parts
            and all(x not in ("", ".", "..") for x in raw_parts)
            and not file.is_absolute()
            and "\\" not in entry.filename
            and kind in (0, stat.S_IFREG, stat.S_IFDIR)
            and not entry.flag_bits & 1
            and not any(part.endswith(".pth") for part in raw_parts),
            "Wheel does not satisfy the import-only overlay path contract",
        )
    infos = [
        entry for entry in members if entry.filename.endswith(".dist-info/METADATA")
    ]
    require(
        len(infos) == 1 and infos[0].file_size < 1_000_000, "Unexpected wheel metadata"
    )
    meta = email.message_from_bytes(archive.read(infos[0]))
    require(
        canonicalize_name(meta["Name"]) == row["project"]
        and meta["Version"] == row["version"]
        and SpecifierSet(meta["Requires-Python"] or "").contains(
            platform.python_version()
        ),
        "Wheel metadata name, version or Python compatibility differs",
    )
    return members, meta.get_all("Requires-Dist", [])


def verify_wheel_file(root, row):
    wheel = root / "wheels" / row["filename"]
    require(
        not wheel.is_symlink()
        and wheel.is_file()
        and wheel.stat().st_size == row["bytes"]
        and sha(wheel) == row["sha256"],
        "Local wheel bytes differ from the approved artifact",
    )
    return wheel


def validate_closure(resolved):
    versions = {
        canonicalize_name(d.metadata["Name"]): d.version
        for d in importlib.metadata.distributions()
    }
    versions.update({row["project"]: row["version"] for row, _ in resolved})
    for row, deps in resolved:
        # The author imports dask.array. Other optional extras are outside this run.
        extra = "array" if row["project"] == "dask" else ""
        for dep in deps:
            requirement = Requirement(dep)
            if requirement.marker is not None and not requirement.marker.evaluate(
                {"extra": extra}
            ):
                continue
            name = canonicalize_name(requirement.name)
            require(
                name in versions
                and requirement.specifier.contains(versions[name], prereleases=True),
                f"Unsatisfied selected wheel dependency: {name}",
            )


def overlay(root, lock):
    temporary = root / "import-overlay.partial"
    temporary.mkdir(mode=0o700, exist_ok=False)
    total = 0
    closure = []
    for row in lock["wheels"]:
        with zipfile.ZipFile(verify_wheel_file(root, row)) as archive:
            members, dependencies = wheel_structure(archive, row)
            total += sum(entry.file_size for entry in members)
            require(
                total <= lock["maximum_expanded_overlay_bytes"],
                "Expanded wheel budget exceeded",
            )
            closure.append((row, dependencies))
            for entry in members:
                if entry.is_dir():
                    continue
                target = temporary / entry.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as dest, archive.open(entry) as source:
                    shutil.copyfileobj(source, dest)
    validate_closure(closure)
    temporary.rename(root / "import-overlay")
    output(
        root / "overlay-verified.json",
        {
            "lock_sha256": LOCK_SHA,
            "expanded_bytes": total,
            "wheel_dependency_closure_verified": True,
        },
    )


def author_namespace(root):
    # Load original class modules without starting unrelated TIAToolbox registry and WSI I/O.
    parent = None
    author = root / "author-source"
    for package in (
        "tiatoolbox",
        "tiatoolbox.models",
        "tiatoolbox.models.architecture",
    ):
        path = author.joinpath(*package.split("."))
        module = types.ModuleType(package)
        module.__path__ = [str(path)]
        module.__spec__ = importlib.machinery.ModuleSpec(
            package, loader=None, is_package=True
        )
        module.__spec__.submodule_search_locations = module.__path__
        require(
            package not in sys.modules, "A foreign toolbox namespace is already loaded"
        )
        sys.modules[package] = module
        if parent is None:
            module.logger = logging.getLogger("tiatoolbox")
        else:
            setattr(parent, package.rsplit(".", 1)[-1], module)
        parent = module


def benchmark(root, lock):
    import numpy as np
    import torch
    import yaml

    overlay_path = root / "import-overlay"
    private_root(overlay_path)
    verified = json.loads((root / "overlay-verified.json").read_bytes())
    require(verified["lock_sha256"] == LOCK_SHA, "Isolated overlay receipt changed")
    sys.path.insert(0, str(overlay_path))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HOME"] = str(root / "unused-hf-cache")

    for row in lock["wheels"]:
        record = importlib.metadata.distribution(row["project"])
        require(
            record.version == row["version"]
            and Path(record.locate_file("")).resolve() == overlay_path.resolve(),
            "Isolated wheel version or module location changed",
        )

    author_namespace(root)
    from tiatoolbox.models.architecture.segformer import Segformer

    selected = yaml.safe_load(
        (root / "author-source/tiatoolbox/data/pretrained_model.yaml").read_bytes()
    )[MODEL_KEY]
    kwargs = selected["architecture"]["kwargs"]
    io = selected["ioconfig"]["kwargs"]
    control = lock["control"]
    require(
        kwargs["encoder_name"] == "mit_b5"
        and kwargs["decoder_segmentation_channels"] == 768
        and kwargs["classes"] == 5
        and kwargs["in_channels"] == 3
        and list(kwargs["class_dict"].values()) == control["discrete_channel_order"]
        and io["patch_input_shape"] == io["patch_output_shape"] == [448, 448]
        and io["stride_shape"] == control["published_stride_pixels"]
        and io["input_resolutions"]
        == io["output_resolutions"]
        == [{"units": "mpp", "resolution": 1.0}],
        "Frozen author architecture, class order or I/O config changed",
    )
    torch.set_num_threads(control["threads"])
    torch.set_num_interop_threads(control["inter_op_threads"])
    torch.manual_seed(control["seed"])
    start = time.perf_counter()
    model = Segformer(**kwargs).cpu().eval()
    build_sec = time.perf_counter() - start
    data = torch.from_numpy(model.preproc(synthetic_rgb())[None])
    start = time.perf_counter()
    first = Segformer.infer_batch(model, data, device="cpu")
    cold_sec = time.perf_counter() - start
    start = time.perf_counter()
    second = Segformer.infer_batch(model, data, device="cpu")
    warm_sec = time.perf_counter() - start
    parameters = sum(p.numel() for p in model.parameters())
    sum_error = float(np.max(np.abs(first.sum(axis=-1, dtype=np.float64) - 1)))
    require(
        84_500_000 <= parameters <= 84_700_000
        and first.shape == (1, 448, 448, 5)
        and first.dtype == np.float32
        and np.isfinite(first).all()
        and np.array_equal(first, second)
        and sum_error < 1e-6,
        "Author CPU synthetic topology or repeated raw output failed",
    )
    return {
        "parameters": parameters,
        "fp32_parameter_bytes": parameters * 4,
        "threads": torch.get_num_threads(),
        "real_author_cpu_forward": True,
        "random_weights_only": True,
        "probabilities_nhwc": list(first.shape),
        "probability_sums_max_abs_error": sum_error,
        "probabilities_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
        "repeat_in_process_exact": True,
        "model_initialization_seconds": build_sec,
        "first_cpu_batch_seconds": cold_sec,
        "repeat_cpu_batch_seconds": warm_sec,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "wheel_versions": {row["project"]: row["version"] for row in lock["wheels"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("verify", "fetch-wheels", "overlay", "benchmark")
    )
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    require(
        (args.out is not None) == (args.step == "benchmark"),
        "The benchmark takes one output",
    )
    root = args.stage_root
    private_root(root)
    lock = read_lock(args.lock)
    verify_platform(lock)
    source = verify_source(root, lock)
    if args.step == "verify":
        print(
            json.dumps(
                {
                    "lock_sha256": LOCK_SHA,
                    "verified_author_sources": source,
                    "wheel_body_bytes": lock["whole_wheel_request_max_bytes"],
                }
            )
        )
    elif args.step == "fetch-wheels":
        fetch_wheels(root, lock)
    elif args.step == "overlay":
        overlay(root, lock)
    else:
        require(
            args.out.parent == root,
            "Benchmark output must be written to the same private stage",
        )
        result = benchmark(root, lock)
        output(args.out, {"experiment": "E431", "lock_sha256": LOCK_SHA, **result})


if __name__ == "__main__":
    os.umask(0o077)
    main()
