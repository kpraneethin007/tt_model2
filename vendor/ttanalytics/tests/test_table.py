import numpy as np
import pytest

from ttanalytics.table import TableCalibration, parse_corners, zone_of

CORNERS = "443.7,529.7;836.3,529.7;760.1,274.1;519.9,274.1"


def test_parse_corners():
    pts = parse_corners(CORNERS)
    assert pts.shape == (4, 2)
    with pytest.raises(ValueError):
        parse_corners("1,2;3,4")


def test_corners_map_to_table_corners():
    cal = TableCalibration.from_string(CORNERS)
    out = cal.to_table(cal.image_corners)
    np.testing.assert_allclose(out, [[0, 0], [0, 152.5], [274, 152.5], [274, 0]], atol=0.01)


def test_round_trip():
    cal = TableCalibration.from_string(CORNERS)
    pts = np.array([[50.0, 30.0], [200.0, 120.0]])
    np.testing.assert_allclose(cal.to_table(cal.to_image(pts)), pts, atol=0.01)


def test_zones():
    assert zone_of(10, 10) == ("near", "long", "left")
    assert zone_of(130, 76) == ("near", "short", "middle")
    assert zone_of(260, 150) == ("far", "long", "right")
    assert zone_of(-5, 10) is None
