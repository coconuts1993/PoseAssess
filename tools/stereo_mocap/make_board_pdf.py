# -*- coding: utf-8 -*-
"""生成 A4 横向标定板 PDF（按真实毫米尺寸，打印时选 100% / 实际大小）。
  ChArUco（带方向，推荐）: python make_board_pdf.py --board charuco:4x3 --square 55
  普通棋盘              : python make_board_pdf.py --board 9x6 --square 25
--board / --square / --marker / --dict 与 stereo_mocap.py 一致（这里单位是 mm）。"""
import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--board", default="charuco:4x3")
ap.add_argument("--square", type=float, default=55.0, help="格子边长 mm")
ap.add_argument("--marker", type=float, default=None, help="ArUco 码边长 mm，默认 0.75×格子")
ap.add_argument("--dict", default="4X4_50")
ap.add_argument("--out", default=None)
a = ap.parse_args()
spec = a.board.lower()
charuco = spec.startswith("charuco")
cols, rows = map(int, spec.split(":")[-1].split("x"))
nx, ny = (cols, rows) if charuco else (cols + 1, rows + 1)   # 方格数
mm = 72 / 25.4
W, H = 297 * mm, 210 * mm
bw, bh = nx * a.square, ny * a.square                         # mm
if bw > 297 - 16 or bh > 210 - 24:
    raise SystemExit(f"板子 {bw:.0f}x{bh:.0f} mm 放不进 A4 横向（需留打印边距），请减小 --square")
x0, y0 = (W - bw * mm) / 2, (H - bh * mm) / 2 + 4 * mm

ops, extra_objs, xobj = [], [], ""
if charuco:
    dname = "DICT_" + a.dict.upper().replace("DICT_", "")
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dname))
    marker = a.marker or a.square * 0.75
    board = cv2.aruco.CharucoBoard((cols, rows), a.square / 1000, marker / 1000, dic)
    ppm = 20                                               # 像素/mm，矢量级清晰
    img = board.generateImage((int(nx * a.square * ppm), int(ny * a.square * ppm)), marginSize=0, borderBits=1)
    img = (img > 127).astype(np.uint8) * 255
    # 检查：生成图能被检测到全部角点
    det = cv2.aruco.CharucoDetector(board).detectBoard(cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=255))
    n_ok = 0 if det[1] is None else len(det[1])
    assert n_ok == (cols - 1) * (rows - 1), f"自检失败：只检测到 {n_ok} 个角点"
    h_, w_ = img.shape
    data = zlib.compress(img.tobytes(), 9)
    extra_objs.append(f"<< /Type /XObject /Subtype /Image /Width {w_} /Height {h_} /ColorSpace /DeviceGray "
                      f"/BitsPerComponent 8 /Interpolate false /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode()
                      + data + b"\nendstream")
    xobj = "/XObject << /Im1 6 0 R >>"
    ops.append(f"q {bw * mm:.3f} 0 0 {bh * mm:.3f} {x0:.3f} {y0:.3f} cm /Im1 Do Q")
    label = (f"ChArUco {cols}x{rows} squares, square {a.square:g} mm, marker {marker:g} mm, {dname}. "
             f"Print at 100% (actual size). Line = 100 mm.")
    fname = f"charuco_{cols}x{rows}_{a.square:g}mm_{a.dict.upper()}_A4.pdf"
else:
    s = a.square * mm
    ops.append("0 g")
    for r in range(ny):
        for c in range(nx):
            if (r + c) % 2 == 0:
                ops.append(f"{x0 + c * s:.3f} {y0 + (ny - 1 - r) * s:.3f} {s:.3f} {s:.3f} re f")
    label = f"Checkerboard {cols}x{rows} inner corners, square {a.square:g} mm. Print at 100% (actual size). Line = 100 mm."
    fname = f"checkerboard_{cols}x{rows}_{a.square:g}mm_A4.pdf"
ly = y0 - 9 * mm
ops.append(f"0 G 0.6 w {x0:.3f} {ly:.3f} m {x0 + 100 * mm:.3f} {ly:.3f} l S")
for t in (0, 50, 100):
    ops.append(f"{x0 + t * mm:.3f} {ly - 1.5 * mm:.3f} m {x0 + t * mm:.3f} {ly + 1.5 * mm:.3f} l S")
ops.append(f"BT /F1 7 Tf {x0:.3f} {ly - 6 * mm:.3f} Td ({label}) Tj ET")
# 方向标记：左上角
ops.append(f"BT /F1 9 Tf {x0:.3f} {y0 + bh * mm + 3 * mm:.3f} Td (TOP-LEFT / origin) Tj ET")
stream = "\n".join(ops).encode("latin-1")
objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W:.3f} {H:.3f}] /Contents 4 0 R "
        f"/Resources << /Font << /F1 5 0 R >> {xobj} >> >>".encode(),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"] + extra_objs
out = bytearray(b"%PDF-1.4\n")
offs = []
for i, o in enumerate(objs, 1):
    offs.append(len(out))
    out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
xref = len(out)
out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
for o in offs:
    out += b"%010d 00000 n \n" % o
out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
p = Path(a.out or Path(__file__).parent / fname)
p.write_bytes(bytes(out))
print("已生成", p, f"（板子 {bw:.0f}x{bh:.0f} mm）")
