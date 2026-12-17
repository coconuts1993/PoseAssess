"""Re-point .venv at the Python in .tools/python (run by PoseAssess.bat and the installer).

A venv stores the absolute path of its base Python ("home") in pyvenv.cfg. After the PoseAssess
folder was moved, renamed or copied to another PC that path no longer exists and the venv does
not start. This script is run with the base Python itself (``python.exe -I fix_venv.py``), so it
writes its own folder as the new home. Nothing is changed while the stored home still works."""
from __future__ import annotations

import sys
from pathlib import Path

EXE_NAMES = ("python.exe", "python3", "python")


def _usable(home: str) -> bool:
    return bool(home) and any((Path(home) / name).is_file() for name in EXE_NAMES)


def main() -> int:
    cfg = Path(__file__).resolve().parent.parent / ".venv" / "pyvenv.cfg"
    if not cfg.is_file():
        return 0
    lines = cfg.read_text(encoding="utf-8").splitlines()
    current = ""
    for line in lines:
        key, sep, value = line.partition("=")
        if sep and key.strip().lower() == "home":
            current = value.strip()
    if _usable(current):
        return 0
    home = str(Path(sys.executable).resolve().parent)
    out, replaced = [], False
    for line in lines:
        key, sep, _ = line.partition("=")
        if sep and key.strip().lower() == "home":
            out.append(f"home = {home}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.insert(0, f"home = {home}")
    cfg.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"PoseAssess: environment re-linked to {home}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
