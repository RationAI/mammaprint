"""Build current xOpat links and migrate links in stored MammaPrint reports."""

from __future__ import annotations

import json
import re
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit


if TYPE_CHECKING:
    from collections.abc import Callable


_ATTRIBUTES = re.compile(
    r"""\s+([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?"""
)
_CONCEPT_MASK = re.compile(
    r"mflow/(?P<experiment>\d+)/(?P<run>[0-9a-f]{32})/artifacts/"
    r"(?P<mask>masks/concept_\d+/[^/]+\.tiff?)"
)
_BUCKET_VIEWER = re.compile(r'("viewer_url"\s*:\s*)("(?:[^"\\]|\\.)*")')


def _mount_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or ".." in path.parts
        or re.search(r"[\\%?#:\x00-\x1f\x7f]", value)
    ):
        raise ValueError(f"Invalid xOpat mount path: {value!r}")
    return value


def build_xopat_artifact_url(xopat: str, mounted_path: str) -> str:
    path = PurePosixPath(_mount_path(mounted_path))
    folder = (
        "" if path.parent == PurePosixPath(".") else quote(path.parent.as_posix()) + "/"
    )
    return f"{xopat.rstrip('/')}/{folder}?{urlencode({'view': '/' + path.as_posix()})}"


def build_xopat_viewer_url(xopat: str, session: dict[str, Any]) -> str:
    fragment = quote(
        json.dumps(session, ensure_ascii=False, separators=(",", ":")), safe=""
    )
    return f"{xopat.rstrip('/')}/v3/#{fragment}"


def viewer_data(path: str, *, lossless: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {"dataID": _mount_path(path), "protocol": "wsi_service"}
    if lossless:
        data["options"] = {"format": "png"}
    return data


def v3_heatmap(shader: dict[str, Any]) -> dict[str, Any]:
    shader = {**shader, "params": dict(shader.get("params", {}))}
    params = shader["params"]
    for key in ("color", "opacity"):
        if key in shader:
            params.setdefault(key, shader.pop(key))
    if params.get("use_channel0") == "r":
        del params[
            "use_channel0"
        ]  # The first channel of the grayscale TIFF is the default.
    cutoff = params.get("threshold")
    if isinstance(cutoff, dict) and cutoff.get("type") == "range_input":
        params["threshold"] = cutoff["default"]
    return shader


def _legacy_session(session: dict[str, Any], artifact_folder: str | None) -> bool:
    # This is the single-slide WSI-service report format. Other viewers can
    # embed their own protocols and shader schemas in the same redirect URL.
    data = session.get("data")
    if (
        not isinstance(data, list)
        or not data
        or not all(isinstance(d, str) for d in data)
    ):
        return False
    backgrounds = session.get("background")
    visualizations = session.get("visualizations")
    if not (
        isinstance(backgrounds, list)
        and len(backgrounds) == 1
        and isinstance(backgrounds[0], dict)
        and isinstance(visualizations, list)
        and len(visualizations) == 1
        and isinstance(visualizations[0], dict)
    ):
        return False
    (background,) = backgrounds
    (visualization,) = visualizations
    index = background.get("dataReference")
    if type(index) is not int or not 0 <= index < len(data):
        return False
    protocol = background.get("protocol")
    if protocol not in (None, f"`/wsi-service/v3/files/info?paths={data[index]}`"):
        return False
    shaders = visualization.get("shaders")
    if (
        not isinstance(shaders, dict)
        or not shaders
        or not all(
            isinstance(shader, dict)
            and shader.get("type") == "heatmap"
            and isinstance(shader.get("params", {}), dict)
            for shader in shaders.values()
        )
    ):
        return False
    if artifact_folder is not None:
        mount, experiment, run, *_ = artifact_folder.split("/")
        legacy = f"mflow/{experiment}/{run}/artifacts/"
        data = [
            f"{mount}/{path.removeprefix('mflow/')}"
            if path.startswith(legacy)
            else path
            for path in data
        ]
    try:
        converted = [
            viewer_data(path, lossless=i != index or bool(background.get("lossless")))
            for i, path in enumerate(data)
        ]
    except ValueError:
        return False
    session["data"] = converted
    session["background"] = [
        {
            "dataReference": index,
            "name": background.get("name", visualization.get("name", "Slide")),
            "visualizationIndex": 0,
        }
    ]
    visualization.pop("lossless", None)
    visualization["shaders"] = {
        key: v3_heatmap(shader) for key, shader in shaders.items()
    }
    return True


class _HrefEdits(HTMLParser):
    def __init__(self, source: str, replace: Callable[[str], str]):
        super().__init__(convert_charrefs=True)
        self.offsets = [0, *(m.end() for m in re.finditer("\n", source))]
        self.replace = replace
        self.edits: list[tuple[int, int, str]] = []
        self.bucket_data = False
        self.feed(source)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script":
            attributes = dict(attrs)
            self.bucket_data = (
                attributes.get("id") == "bucket-data"
                and attributes.get("type") == "application/json"
            )
            return
        if tag not in {"a", "iframe"}:
            return
        attributes = {"href"} if tag == "a" else {"srcdoc", "data-srcdoc"}
        links = [(key, value) for key, value in attrs if key in attributes]
        if len(links) != 1 or not (href := links[0][1]):
            return
        attribute = links[0][0]
        updated = (
            self.replace(href) if tag == "a" else _rewrite_html(href, self.replace)
        )
        if updated == href:
            return
        raw = self.get_starttag_text()
        assert raw is not None
        for attr in _ATTRIBUTES.finditer(raw):
            if attr.group(1).lower() != attribute:
                continue
            i = next(i for i in (2, 3, 4) if attr.group(i) is not None)
            if unescape(attr.group(i)) != href:
                continue
            line, column = self.getpos()
            start = self.offsets[line - 1] + column
            value = escape(updated, quote=True)
            self.edits.append(
                (
                    start + attr.start(i),
                    start + attr.end(i),
                    f'"{value}"' if i == 4 else value,
                )
            )
            return
        raise ValueError("Could not locate the xOpat report link safely.")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.bucket_data = False

    def handle_data(self, data: str) -> None:
        if not self.bucket_data:
            return
        line, column = self.getpos()
        start = self.offsets[line - 1] + column
        for match in _BUCKET_VIEWER.finditer(data):
            original = json.loads(match[2])
            updated = self.replace(original)
            if original != updated:
                self.edits.append(
                    (start + match.start(2), start + match.end(2), json.dumps(updated))
                )


def _rewrite_html(source: str, replace: Callable[[str], str]) -> str:
    parser = _HrefEdits(source, replace)
    if not parser.edits:
        return source
    result: list[str] = []
    end = 0
    for start, stop, value in parser.edits:
        result.extend((source[end:start], value))
        end = stop
    result.append(source[end:])
    return "".join(result)


def rewrite_xopat_report_links(
    html: bytes, xopat: str, *, artifact_folder: str | None = None
) -> tuple[bytes, dict[str, int]]:
    """Rewrite only generated links, preserving all other HTML bytes."""
    origin = urlsplit(xopat)
    prefix = origin.path.rstrip("/")
    folder = _mount_path(artifact_folder) if artifact_folder is not None else None
    if folder is not None and not re.fullmatch(
        r"[^/]+/\d+/[0-9a-f]{32}/artifacts(?:/[^/]+)*", folder
    ):
        raise ValueError("Expected the mounted folder of the MLflow artifact.")
    counts = {"legacy_viewers": 0, "concept_viewers": 0, "legacy_artifact_previews": 0}

    def replace(href: str) -> str:
        if not href.startswith(xopat.rstrip("/") + "/"):
            return href
        url = urlsplit(href)
        if (url.scheme, url.netloc) != (origin.scheme, origin.netloc):
            return href
        if url.path == prefix + "/index.php" and not url.fragment:
            query = parse_qs(url.query)
            paths, views = query.get("p", []), query.get("view", [])
            if len(paths) == len(views) == 1 and "/" not in views[0]:
                result = build_xopat_artifact_url(
                    xopat, paths[0].strip("/") + "/" + views[0]
                )
                counts["legacy_artifact_previews"] += 1
                return result
        legacy = url.path == prefix + "/xopat/redirect.php"
        if not url.fragment or not (legacy or (folder and url.path == prefix + "/v3/")):
            return href
        try:
            session = json.loads(unquote(url.fragment))
        except ValueError:
            return href
        if not isinstance(session, dict):
            return href
        if legacy:
            if not _legacy_session(session, folder):
                return href
            counts["legacy_viewers"] += 1
        else:
            changed = False
            references = session.get("data")
            if not isinstance(references, list):
                return href
            for data in references:
                if not isinstance(data, dict) or not isinstance(
                    data.get("dataID"), str
                ):
                    continue
                match = _CONCEPT_MASK.fullmatch(data["dataID"])
                if not match:
                    continue
                assert folder is not None
                if folder.split("/")[1:4] != [
                    match["experiment"],
                    match["run"],
                    "artifacts",
                ]:
                    raise ValueError(
                        "The concept viewer link points to a different MLflow run."
                    )
                data["dataID"] = f"{folder}/{match['mask']}"
                changed = True
            if not changed:
                return href
            counts["concept_viewers"] += 1
        return build_xopat_viewer_url(xopat, session)

    return _rewrite_html(html.decode("utf-8"), replace).encode("utf-8"), counts
