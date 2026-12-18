"""A simple 3D head avatar that follows the live head pose (ported from tools/stereo_mocap).

The head is a polygon model in the head frame (x forward, y left, z up; origin = ear midpoint):
an ellipsoid face / hair plus eyes, brows, nose, mouth and ears. It is drawn with OpenCV
(painter's algorithm: back faces culled, far polygons first), so no OpenGL is needed.
:func:`render_head_panel` gives the square panel image shown on "3c. Live 3D".
"""
from __future__ import annotations

import numpy as np


class HeadAvatar:
    """Polygon head model; colours are BGR."""
    SKIN, SKIN_DARK, HAIR = (150, 185, 235), (120, 150, 200), (40, 45, 60)
    EYE, NOSE, MOUTH, EAR = (30, 30, 30), (60, 60, 220), (70, 40, 190), (130, 165, 220)

    def __init__(self, depth: float = 0.20, width: float = 0.16, height: float = 0.22,
                 n_lat: int = 12, n_lon: int = 20):
        a, b, c = depth / 2, width / 2, height / 2
        self.abc = np.array([a, b, c])
        off = np.array([0.01, 0.0, 0.02])  # ellipsoid centre vs ear midpoint: a bit forward/up
        self.off = off
        polys = []  # (vertices (k, 3), colour, normal or None (two-sided), outline)

        def surf(th, ph):  # th: 0 (top) .. pi (bottom); ph: 0 = straight ahead, + to the left
            return off + np.array([a * np.sin(th) * np.cos(ph), b * np.sin(th) * np.sin(ph),
                                   c * np.cos(th)])

        ths = np.linspace(0, np.pi, n_lat + 1)
        phs = np.linspace(-np.pi, np.pi, n_lon + 1)
        for i in range(n_lat):
            for j in range(n_lon):
                v = np.array([surf(ths[i], phs[j]), surf(ths[i], phs[j + 1]),
                              surf(ths[i + 1], phs[j + 1]), surf(ths[i + 1], phs[j])])
                m = (ths[i] + ths[i + 1]) / 2
                p = (phs[j] + phs[j + 1]) / 2
                n = (v.mean(0) - off) / self.abc ** 2
                n /= np.linalg.norm(n)
                if m < np.radians(50) or (m < np.radians(100) and abs(p) > np.radians(110)):
                    col = self.HAIR  # top and back of the head
                elif abs(p) < np.radians(70):
                    col = self.SKIN
                else:
                    col = self.SKIN_DARK
                polys.append((v, col, n, True))

        def on_face(y, z, out=0.003):  # point on the front of the ellipsoid at (y, z)
            r = 1 - (y / b) ** 2 - ((z - off[2]) / c) ** 2
            return np.array([off[0] + a * np.sqrt(max(r, 0.05)) + out, y, z])

        def ellipse_on_face(yc, zc, ry, rz, k=10, out=0.003):
            t = np.linspace(0, 2 * np.pi, k, endpoint=False)
            return np.array([on_face(yc + ry * np.cos(q), zc + rz * np.sin(q), out) for q in t])

        fwd = np.array([1.0, 0, 0])
        for sgn in (1, -1):  # eyes (white + pupil) and brows
            polys.append((ellipse_on_face(sgn * 0.033, 0.035, 0.016, 0.009, out=0.002),
                          (235, 235, 235), fwd, False))
            polys.append((ellipse_on_face(sgn * 0.033, 0.035, 0.007, 0.007, out=0.004),
                          self.EYE, fwd, False))
            polys.append((np.array([on_face(sgn * 0.018, 0.055, 0.003),
                                    on_face(sgn * 0.050, 0.058, 0.003),
                                    on_face(sgn * 0.050, 0.052, 0.003),
                                    on_face(sgn * 0.018, 0.050, 0.003)]), self.HAIR, fwd, False))
        # nose: base on the face, tip 3 cm forward
        base_l, base_r = on_face(0.016, -0.005, 0), on_face(-0.016, -0.005, 0)
        top = on_face(0, 0.03, 0)
        tip = on_face(0, 0.0, 0) + np.array([0.03, 0, 0])
        for tri in ((top, base_l, tip), (top, tip, base_r), (base_l, base_r, tip)):
            tri = np.array(tri)
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n /= np.linalg.norm(n)
            if n @ (tri.mean(0) - off) < 0:
                n = -n
            polys.append((tri, self.NOSE, n, True))
        polys.append((ellipse_on_face(0, -0.045, 0.025, 0.007, k=12, out=0.002), self.MOUTH,
                      fwd, False))
        for sgn in (1, -1):  # ears: vertical ellipses on both sides, two-sided
            t = np.linspace(0, 2 * np.pi, 10, endpoint=False)
            ear = np.array([[-0.005 + 0.016 * np.cos(q), sgn * (b + 0.006),
                             0.005 + 0.028 * np.sin(q)] for q in t])
            polys.append((ear, self.EAR, None, True))
        self.polys = polys

    def world_polys(self, R: np.ndarray, c: np.ndarray) -> list:
        """The polygons rotated by ``R`` (head -> world) and moved to ``c``."""
        return [(c + v @ R.T, col, None if n is None else R @ n, wire)
                for v, col, n, wire in self.polys]

    @staticmethod
    def render(img: np.ndarray, polys: list, M: np.ndarray, t: np.ndarray, scale: float,
               cx: float, cy: float, grey: bool = False) -> None:
        """Orthographic view: ``view = M @ p + t``; screen = (cx + scale * v0, cy + scale * v1),
        v2 = depth (larger = farther). Draws into ``img`` (BGR)."""
        import cv2

        items = []
        light = np.array([-0.4, -0.6, -0.7])
        light /= np.linalg.norm(light)
        for v, col, n, _ in polys:
            q = v @ M.T + t
            if n is not None:
                nv = M @ n
                if nv[2] > 0.05:  # back face
                    continue
                shade = 0.55 + 0.45 * max(0.0, float(nv @ light))
            else:
                shade = 0.85
            if grey:
                g = int(np.mean(col) * 0.6)
                col = (g, g, g)
            colr = tuple(int(min(255, ch * shade)) for ch in col)
            pts = np.stack([cx + scale * q[:, 0], cy + scale * q[:, 1]], 1)
            items.append((q[:, 2].mean(), pts, colr))
        items.sort(key=lambda it: -it[0])  # far ones first
        for _, pts, colr in items:
            p = np.round(pts * 4).astype(np.int32)  # sub-pixel (shift=2)
            cv2.fillPoly(img, [p], colr, cv2.LINE_AA, shift=2)


def _panel_view() -> np.ndarray:
    """Fixed view of the panel: from the front, a little from the right and above."""
    M0 = np.array([[0, 1.0, 0], [0, 0, -1.0], [-1.0, 0, 0]])  # screen right = head left, ...
    yaw, pitch = np.radians(-15), np.radians(10)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0],
                   [-np.sin(pitch), 0, np.cos(pitch)]])
    return M0 @ Rz @ Ry


PANEL_VIEW = _panel_view()


def put_text_outlined(img: np.ndarray, text: str, org, scale: float, color) -> None:
    """Text with a black outline (readable on any background)."""
    import cv2

    x, y = org
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1,
                    cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render_head_panel(avatar: HeadAvatar, head: dict | None, zeroed: bool, size: int = 220,
                      last_R: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Square BGR panel with the avatar turned by the head pose relative to the reference
    (``head["R_rel"]``) and the yaw / pitch / roll. Without a valid head the last pose
    (``last_R``) is drawn in grey. Returns ``(image, R used)``."""
    import cv2

    img = np.empty((size, size, 3), np.uint8)
    img[:] = (45, 35, 30)
    valid = bool(head and head.get("valid") and head.get("R_rel") is not None)
    R = np.asarray(head["R_rel"], float) if valid else last_R
    if R is None:
        R = np.eye(3)
    HeadAvatar.render(img, avatar.world_polys(R, np.zeros(3)), PANEL_VIEW, np.zeros(3),
                      size * 2.6, size / 2, size / 2 + 8, grey=not valid)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), (200, 200, 200), 1)
    put_text_outlined(img, "HEAD (zeroed)" if zeroed else "HEAD (vs cam01)", (6, 16), 0.45,
                      (230, 230, 230))
    if valid:
        yw, pt, rl = head["ypr"]
        put_text_outlined(img, f"Y{yw:+5.0f} P{pt:+5.0f} R{rl:+5.0f}", (6, size - 8), 0.45,
                          (0, 255, 255))
    else:
        put_text_outlined(img, "no head", (6, size - 8), 0.45, (150, 150, 150))
    return img, R
