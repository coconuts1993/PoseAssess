"""Download the 2D pose models (rtmlib ONNX files) of the chosen speed tiers.

The files go into rtmlib's own cache (``%USERPROFILE%\\.cache\\rtmlib\\hub\\checkpoints``), the
folder the offline pipeline (Pose2Sim), the "3c. Live 3D" page and tools/stereo_mocap all read,
so PoseAssess runs without internet afterwards. The model URLs are taken from rtmlib itself, so
they always match the installed rtmlib version. Files already present are skipped.

    python deploy/download_models.py                       # all tiers
    python deploy/download_models.py --tiers fast,medium   # only these

Tiers (2D model + person detector), the same as the pose models in PoseAssess:
    fast      RTMPose-s 256x192 + YOLOX-tiny   HALPE_26   real time, any PC
    medium    RTMPose-m 256x192 + YOLOX-m      HALPE_26   real time with a GPU
    accurate  RTMPose-x 384x288 + YOLOX-x      HALPE_26   offline, most accurate body model
    latest    RTMW-x 384x288   + YOLOX-m       COCO_133   newest: whole body incl. 68 face
              (+ RTMW-x-l 256x192, the "Whole body" model)  and 42 hand points
"""
from __future__ import annotations

import argparse
import sys

# tier -> (description, [(rtmlib solution, rtmlib mode), ...])
TIERS = {
    "fast": ("RTMPose-s 256x192 + YOLOX-tiny (HALPE_26)", [("BodyWithFeet", "lightweight")]),
    "medium": ("RTMPose-m 256x192 + YOLOX-m (HALPE_26)", [("BodyWithFeet", "balanced")]),
    "accurate": ("RTMPose-x 384x288 + YOLOX-x (HALPE_26)", [("BodyWithFeet", "performance")]),
    "latest": ("RTMW-x 384x288 / RTMW-x-l 256x192 + YOLOX-m (COCO_133 whole body)",
               [("Wholebody", "performance"), ("Wholebody", "balanced")]),
}


def _solution(name: str):
    if name == "BodyWithFeet":
        from rtmlib.tools.solution.body_with_feet import BodyWithFeet
        return BodyWithFeet
    from rtmlib.tools.solution.wholebody import Wholebody
    return Wholebody


def model_urls(tier: str) -> list[str]:
    urls: list[str] = []
    for sol, mode in TIERS[tier][1]:
        spec = _solution(sol).MODE[mode]
        urls += [u for u in (spec["det"], spec["pose"]) if u not in urls]
    return urls


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiers", default="fast,medium,accurate,latest",
                    help="comma-separated: " + ", ".join(TIERS) + " (or 'all')")
    args = ap.parse_args(argv)
    wanted = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    if wanted == ["all"]:
        wanted = list(TIERS)
    unknown = [t for t in wanted if t not in TIERS]
    if unknown:
        print(f"Unknown tier(s): {', '.join(unknown)}. Choose from: {', '.join(TIERS)}")
        return 2

    from rtmlib.tools.file import download_checkpoint

    failed = []
    done = set()
    for tier in wanted:
        print(f"\n== {tier}: {TIERS[tier][0]}")
        for url in model_urls(tier):
            if url in done:
                continue
            done.add(url)
            try:
                path = download_checkpoint(url)
                print(f"   ok  {path}")
            except Exception as e:  # noqa: BLE001 - keep going, report at the end
                failed.append((tier, url, e))
                print(f"   FAILED {url}\n          {type(e).__name__}: {e}")
    if failed:
        print(f"\n{len(failed)} model file(s) could not be downloaded. PoseAssess will try "
              "again the first time it needs them (internet required then).")
        return 1
    print("\nAll models are in place.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
