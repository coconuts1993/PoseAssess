"""Camera devices of this PC for "Scan cameras" / "Use found cameras" on 3b. Capture.

* :func:`list_video_devices` - DirectShow video device names in device-index order (Windows;
  via the ffmpeg of imageio-ffmpeg). OpenCV's DirectShow backend (``camera.open_capture``)
  enumerates the same device category in the same order, so name ``i`` belongs to index ``i``.
* :func:`is_virtual` - OBS / NDI / Snap Camera … : software cameras that are never one of the
  capture cameras.
* :func:`assign_devices` - which device index each project camera gets.
"""
from __future__ import annotations

import logging
import re
import subprocess
import sys

log = logging.getLogger(__name__)

_VIRTUAL = re.compile(
    r"virtual|\bobs\b|obs-camera|\bndi\b|snap camera|manycam|xsplit|splitcam|"
    r"nvidia broadcast|e2esoft|vcam\b|camtwist|youcam|mmhmm|chromacam|webcamoid",
    re.IGNORECASE)


def is_virtual(name: str | None) -> bool:
    """True for software (virtual) cameras such as "OBS Virtual Camera"."""
    return bool(name) and bool(_VIRTUAL.search(name))


def parse_dshow_devices(text: str) -> list[str]:
    """Video device names from ``ffmpeg -list_devices true -f dshow -i dummy`` (stderr), in
    order. Understands both the current format (``"name" (video)``) and the old one (a
    "DirectShow video devices" header, then the names)."""
    names: list[str] = []
    section = None
    for raw in text.splitlines():
        line = re.sub(r"^\[[^\]]*\]\s*", "", raw.strip()).strip()
        low = line.lower()
        if low.startswith("directshow video devices"):
            section = "video"
            continue
        if low.startswith("directshow audio devices"):
            section = "audio"
            continue
        if low.startswith("alternative name"):
            continue
        m = re.match(r'^"(.+)"\s*(?:\(([^)]*)\))?\s*$', line)
        if not m:
            continue
        kind = (m.group(2) or section or "").lower()
        if "video" in kind:
            names.append(m.group(1))
    return names


def list_video_devices(timeout_s: float = 10.0) -> list[str]:
    """DirectShow video device names, index order; [] when not on Windows or when ffmpeg is
    not available (the scan then shows indices only)."""
    if sys.platform != "win32":
        return []
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        log.debug("ffmpeg not available for listing cameras", exc_info=True)
        return []
    try:
        r = subprocess.run([exe, "-hide_banner", "-list_devices", "true", "-f", "dshow",
                            "-i", "dummy"], capture_output=True, text=True, errors="replace",
                           timeout=timeout_s,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:  # noqa: BLE001
        log.debug("ffmpeg -list_devices failed", exc_info=True)
        return []
    return parse_dshow_devices((r.stderr or "") + "\n" + (r.stdout or ""))


def describe(found: list[dict], names: list[str]) -> list[dict]:
    """Copies of the probe results (``{index, width, height, fps}``) with ``name`` and
    ``virtual`` added (name "" when unknown)."""
    out = []
    for d in found:
        i = int(d.get("index", -1))
        name = names[i] if 0 <= i < len(names) else ""
        out.append({**d, "name": name, "virtual": is_virtual(name)})
    return out


def assign_devices(cams: list[str], current: dict[str, object],
                   devices: list[int]) -> dict[str, int | None]:
    """Device index for every camera in ``cams`` (in that order) from the usable ``devices``.

    A camera whose current source is one of ``devices`` keeps it (so a calibrated camera stays
    the same physical camera); the other devices go to the remaining cameras in index order;
    a camera left without a device gets None (to be disabled)."""
    out: dict[str, int | None] = {}
    taken: set[int] = set()
    devs = sorted(dict.fromkeys(int(i) for i in devices))
    for c in cams:
        src = current.get(c)
        if isinstance(src, int) and not isinstance(src, bool) and src in devs \
                and src not in taken:
            out[c] = src
            taken.add(src)
    free = [i for i in devs if i not in taken]
    for c in cams:
        if c not in out:
            out[c] = free.pop(0) if free else None
    return {c: out[c] for c in cams}
