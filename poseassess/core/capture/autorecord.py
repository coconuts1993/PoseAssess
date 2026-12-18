"""Automatic start / stop of capture takes ("Auto record" on 3b. Capture).

* :class:`TimedTake` - a countdown, then one take of a fixed length (or until it is stopped).
* :class:`PresenceTrigger` - starts a take once a person has been in view of the watched camera
  for ``start_hold_s`` and stops it when nobody was seen for ``stop_hold_s``; every visit gives
  one take.
* :class:`PersonDetector` - rtmlib's YOLOX-tiny person detector (the detector of the "Fast" pose
  model, so it is installed with PoseAssess), on the CPU.
* :class:`DetectorThread` - runs a detector on the newest frame of one camera a few times per
  second in a worker thread; the page polls :meth:`DetectorThread.result`.

The two state machines get the time as an argument and hold no clock, so they are tested
without cameras or models.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

START = "start"
STOP = "stop"


class TimedTake:
    """Countdown of ``countdown_s``, then one take, stopped after ``duration_s`` (0: the take
    runs until it is stopped by hand).

    Per tick the page calls :meth:`update`; on ``"start"`` it starts the take and calls
    :meth:`started`, on ``"stop"`` it stops the take. :attr:`done` is True once the take is over
    (also when it was stopped by hand)."""

    def __init__(self, countdown_s: float, duration_s: float, now: float):
        self.countdown_s = max(0.0, float(countdown_s))
        self.duration_s = max(0.0, float(duration_s))
        self.armed_at = float(now)
        self.started_at: float | None = None
        self.done = False

    def update(self, now: float, recording: bool) -> str | None:
        if self.done:
            return None
        if self.started_at is None:
            return START if now - self.armed_at >= self.countdown_s else None
        if not recording:  # stopped by hand, or the take failed
            self.done = True
            return None
        if self.duration_s > 0 and now - self.started_at >= self.duration_s:
            self.done = True
            return STOP
        return None

    def started(self, now: float) -> None:
        self.started_at = float(now)

    def status(self, now: float) -> tuple[str, float | None]:
        """``("countdown", s left)``, ``("recording", s left or None)`` or ``("done", None)``."""
        if self.done:
            return "done", None
        if self.started_at is None:
            return "countdown", max(0.0, self.countdown_s - (now - self.armed_at))
        if self.duration_s > 0:
            return "recording", max(0.0, self.duration_s - (now - self.started_at))
        return "recording", None


class PresenceTrigger:
    """Start / stop takes from person detections of one camera.

    :meth:`update` gets ``present``: True / False for a new detection result, None when no new
    result arrived since the last call (the detector runs slower than the page's timer).

    * not recording: ``"start"`` once every result of the last ``start_hold_s`` showed a person
      (one result without a person restarts the wait);
    * recording: ``"stop"`` when no person was seen for ``stop_hold_s`` (results that do not
      arrive count as "nobody", so a camera that stops delivering ends the take), but not before
      the take is ``min_take_s`` long; ``max_take_s`` > 0 splits a long visit into takes of at
      most that length (the next take starts after ``start_hold_s`` again).
    """

    def __init__(self, start_hold_s: float = 0.5, stop_hold_s: float = 2.0,
                 min_take_s: float = 1.0, max_take_s: float = 0.0):
        self.start_hold_s = max(0.0, float(start_hold_s))
        self.stop_hold_s = max(0.0, float(stop_hold_s))
        self.min_take_s = max(0.0, float(min_take_s))
        self.max_take_s = max(0.0, float(max_take_s))
        self.first_seen: float | None = None  # start of the current run of "person" results
        self.last_seen: float | None = None   # time of the last "person" result
        self.take_started: float | None = None
        self.takes = 0

    def update(self, now: float, present: bool | None, recording: bool) -> str | None:
        if present is True:
            if self.first_seen is None:
                self.first_seen = now
            self.last_seen = now
        elif present is False:
            self.first_seen = None
        if not recording:
            self.take_started = None
            if (present is not False and self.first_seen is not None
                    and now - self.first_seen >= self.start_hold_s):
                return START
            return None
        if self.take_started is None:  # a take the page started without calling started()
            self.take_started = now
        length = now - self.take_started
        if self.max_take_s > 0 and length >= self.max_take_s:
            self.first_seen = None
            return STOP
        if length < self.min_take_s:
            return None
        seen = self.last_seen if self.last_seen is not None else self.take_started
        if now - max(seen, self.take_started) >= self.stop_hold_s:
            return STOP
        return None

    def started(self, now: float) -> None:
        self.take_started = float(now)
        self.takes += 1

    def waiting_s(self, now: float) -> float | None:
        """Seconds a person has been in view while waiting to start (None: nobody)."""
        return None if self.first_seen is None else max(0.0, now - self.first_seen)


def person_boxes(outputs, ratio: float, shape, score_thr: float = 0.5,
                 min_height: float = 0.15) -> np.ndarray:
    """``(N, 5)`` person boxes ``x1, y1, x2, y2, score`` (image pixels) from the output of an
    rtmlib YOLOX ONNX model with built-in NMS (``(1, N, 5)`` in model-input pixels).

    ``min_height``: boxes lower than this fraction of the image height are dropped (people far
    behind the capture volume, pictures on the wall)."""
    a = np.asarray(outputs, dtype=np.float32)
    if a.ndim == 3:
        a = a[0]
    if a.ndim != 2 or a.shape[-1] < 5 or not len(a):
        return np.zeros((0, 5), np.float32)
    boxes = a[:, :4] / float(ratio or 1.0)
    scores = a[:, 4]
    heights = boxes[:, 3] - boxes[:, 1]
    keep = (scores >= score_thr) & (heights >= float(min_height) * float(shape[0]))
    return np.concatenate([boxes[keep], scores[keep, None]], axis=1).astype(np.float32)


class PersonDetector:
    """YOLOX-tiny person detector of rtmlib's ``BodyWithFeet`` "lightweight" mode (the "Fast"
    pose tier). The model is downloaded on first use if it is not in rtmlib's cache yet.

    ``detector(img_bgr)`` -> ``(N, 5)`` boxes ``x1, y1, x2, y2, score``."""

    def __init__(self, score_thr: float = 0.5, min_height: float = 0.15, device: str = "cpu"):
        from rtmlib import YOLOX
        from rtmlib.tools.solution.body_with_feet import BodyWithFeet

        spec = BodyWithFeet.MODE["lightweight"]
        self.model = YOLOX(spec["det"], model_input_size=spec["det_input_size"],
                           backend="onnxruntime", device=device)
        self.score_thr = float(score_thr)
        self.min_height = float(min_height)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        m = self.model
        x, ratio = m.preprocess(img)
        out = np.asarray(m.inference(x)[0])
        if out.shape[-1] == 5:
            return person_boxes(out, ratio, img.shape, self.score_thr, self.min_height)
        # a model without built-in NMS: rtmlib's own post-processing (boxes only)
        res = m.postprocess(out, ratio)
        boxes = np.asarray(res[0] if isinstance(res, tuple) else res, np.float32).reshape(-1, 4)
        if not len(boxes):
            return np.zeros((0, 5), np.float32)
        keep = (boxes[:, 3] - boxes[:, 1]) >= self.min_height * img.shape[0]
        boxes = boxes[keep]
        return np.concatenate([boxes, np.ones((len(boxes), 1), np.float32)], axis=1)


class DetectorThread:
    """Runs ``make_detector()`` once in a daemon thread (loading may download the model), then
    the detector on the newest frame from ``get_frame()`` (an object with ``.t`` and ``.image``,
    or None) at most ``rate_hz`` times per second; a frame is never processed twice.

    :meth:`result` -> ``(seq, t_monotonic, boxes)`` of the newest detection, or None. ``seq``
    grows with every result, so the caller can tell a new result from an old one.
    :attr:`error` holds the reason when the detector cannot be loaded or keeps failing."""

    def __init__(self, get_frame: Callable[[], object], make_detector: Callable[[], Callable],
                 rate_hz: float = 4.0):
        self._get_frame = get_frame
        self._make = make_detector
        self.period = 1.0 / max(0.1, float(rate_hz))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._result: Optional[tuple[int, float, np.ndarray]] = None
        self._seq = 0
        self.ready = False
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name="person-detector", daemon=True)

    def start(self) -> "DetectorThread":
        self._thread.start()
        return self

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout_s)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def result(self) -> Optional[tuple[int, float, np.ndarray]]:
        with self._lock:
            return self._result

    def _run(self) -> None:
        try:
            detector = self._make()
        except Exception as e:  # noqa: BLE001 - shown on the page
            log.exception("person detector could not be loaded")
            self.error = f"person detector not available: {type(e).__name__}: {e}"
            return
        self.ready = True
        last_t = None
        failures = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            frame = None
            try:
                frame = self._get_frame()
            except Exception:  # noqa: BLE001
                log.debug("get_frame failed", exc_info=True)
            if frame is not None and getattr(frame, "t", None) != last_t:
                last_t = getattr(frame, "t", None)
                try:
                    boxes = np.asarray(detector(frame.image), np.float32).reshape(-1, 5)
                    failures = 0
                    self.error = None
                except Exception as e:  # noqa: BLE001
                    failures += 1
                    log.debug("person detection failed", exc_info=True)
                    if failures >= 5:
                        self.error = f"person detection fails: {type(e).__name__}: {e}"
                    boxes = None
                if boxes is not None:
                    with self._lock:
                        self._seq += 1
                        self._result = (self._seq, time.monotonic(), boxes)
            self._stop.wait(max(0.0, self.period - (time.monotonic() - t0)))
