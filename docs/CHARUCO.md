# ChArUco calibration boards

Project page -> **Calibration board**: choose *ChArUco* and enter the board as printed:
squares columns x rows, square size (mm), marker size (0 = 0.75 x square), ArUco
dictionary (default `DICT_4X4_50`) and the first marker id (0 unless several boards share
one dictionary). Tick **Use a different board for the extrinsics** to calibrate the
intrinsics with a small board and the scene with a big one, e.g.

| use        | board                       | squares | square | marker   |
|------------|-----------------------------|---------|--------|----------|
| intrinsics | charuco_7x5_35mm_4X4_50_A4  | 7 x 5   | 35 mm  | 26.25 mm |
| extrinsics | charuco_4x3_55mm_4X4_50_A4  | 4 x 3   | 55 mm  | 41.25 mm |
| extrinsics | same layout, 4 x A4 tiled   | 4 x 3   | 90 mm  | 67.5 mm  |

(PDFs: `tools/stereo_mocap/`.) Measure one printed square and enter what you measure.

What changes compared with a plain checkerboard:

* **Intrinsics** - partly visible / partly covered boards are used (each corner has an id);
  views with fewer than 6 corners or corners on one line are skipped. The solve is the same
  `cv2.calibrateCamera` call. A 4-fold stability check (both board types) warns when the
  focal length changes > 5 % between subsets of the views; when the default model is that
  unstable, an fx = fy model is tried and kept if it is clearly more stable.
* **Extrinsics** - *Auto-detect* finds the corners with their ids (median over the frames
  of the extrinsic video / images) and saves them in `points.json` with `"ids"`. The world
  origin is ChArUco corner id 0 and the axes follow the board (X down the rows, Y along a
  row, Z out of the printed face), identical in every camera: no origin to confirm, no
  reverse / rotate. A camera that sees only part of the board (even without corner 0) still
  gets the same world frame. The multi-view check uses the corners all cameras saw.
* Detection: OpenCV's default ChArUco detector, then sub-pixel + refine-markers, then
  aggressive thresholds for far boards, each also on a 2x up-sampled image; then
  `cornerSubPix` with a window inside the white rim (removes the +0.5 px offset of the
  OpenCV 4.x ChArUco corners) and a neighbour-consistency check that drops corners next to
  a hand or the board edge.

Tests: `tests/test_charuco_calibration.py` (synthetic views with known ground truth).
