"""Table calibration: map image pixels to table coordinates.

Table coordinates are in centimetres on the playing surface:
  x runs along the length, 0 at the near end line to 274 at the far end line,
  y runs across the width, 0 at the near-left corner to 152.5 at the right.
The net sits at x = 137.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

TABLE_LENGTH_CM = 274.0
TABLE_WIDTH_CM = 152.5
NET_X_CM = TABLE_LENGTH_CM / 2

# Corner order expected from the user / detector, as seen in the image:
# near-left, near-right, far-right, far-left.
TABLE_CORNERS_CM = np.array(
    [
        [0.0, 0.0],
        [0.0, TABLE_WIDTH_CM],
        [TABLE_LENGTH_CM, TABLE_WIDTH_CM],
        [TABLE_LENGTH_CM, 0.0],
    ],
    dtype=np.float32,
)

DEPTH_BANDS = ("short", "half-long", "long")
WIDTH_BANDS = ("left", "middle", "right")


def parse_corners(text: str) -> np.ndarray:
    """Parse "x1,y1;x2,y2;x3,y3;x4,y4" into a (4, 2) float array."""
    pts = [tuple(float(v) for v in p.split(",")) for p in text.strip().split(";") if p.strip()]
    if len(pts) != 4 or any(len(p) != 2 for p in pts):
        raise ValueError("Expected 4 corners as 'x1,y1;x2,y2;x3,y3;x4,y4'")
    return np.array(pts, dtype=np.float32)


@dataclass
class TableCalibration:
    image_corners: np.ndarray  # (4, 2) pixels, order: near-left, near-right, far-right, far-left

    def __post_init__(self) -> None:
        self.image_corners = np.asarray(self.image_corners, dtype=np.float32).reshape(4, 2)
        self._img_to_table = cv2.getPerspectiveTransform(self.image_corners, TABLE_CORNERS_CM)
        self._table_to_img = np.linalg.inv(self._img_to_table)

    @classmethod
    def from_string(cls, text: str) -> "TableCalibration":
        return cls(parse_corners(text))

    def to_table(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._img_to_table).reshape(-1, 2)

    def to_image(self, pts_cm: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_cm, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._table_to_img).reshape(-1, 2)

    def contains_px(self, x: float, y: float, margin_px: float = 0.0) -> bool:
        poly = self.image_corners.reshape(-1, 1, 2)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= -margin_px

    def net_line_px(self) -> np.ndarray:
        return self.to_image(np.array([[NET_X_CM, 0.0], [NET_X_CM, TABLE_WIDTH_CM]]))

    def mask(self, shape: tuple[int, int], dilate_px: int = 0) -> np.ndarray:
        m = np.zeros(shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(m, self.image_corners.astype(np.int32), 255)
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
            m = cv2.dilate(m, k)
        return m


def side_of(x_cm: float) -> str:
    return "near" if x_cm < NET_X_CM else "far"


def zone_of(x_cm: float, y_cm: float) -> tuple[str, str, str] | None:
    """Return (side, depth band, width band) for a point on the table, or None if off it.

    Depth is measured from the net towards that side's end line, so "short" is near the net.
    Width is from the near-left corner's point of view (y = 0 is "left").
    """
    if not (0 <= x_cm <= TABLE_LENGTH_CM and 0 <= y_cm <= TABLE_WIDTH_CM):
        return None
    side = side_of(x_cm)
    dist_from_net = abs(x_cm - NET_X_CM)
    d = min(int(dist_from_net / (NET_X_CM / 3)), 2)
    w = min(int(y_cm / (TABLE_WIDTH_CM / 3)), 2)
    return side, DEPTH_BANDS[d], WIDTH_BANDS[w]
