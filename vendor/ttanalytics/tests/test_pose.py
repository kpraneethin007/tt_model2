import numpy as np

from ttanalytics.pose import choose_players
from ttanalytics.table import TABLE_LENGTH_CM, TABLE_WIDTH_CM, TableCalibration

CAL = TableCalibration.from_string("525,732;1276,682;899,381;361,401")


def person_at(x_cm: float, y_cm: float) -> tuple[np.ndarray, np.ndarray]:
    """A fake skeleton whose hips sit at a table-plane position."""
    hip = CAL.to_image(np.float32([[x_cm, y_cm]]))[0]
    kp = np.tile(hip, (17, 1)).astype(np.float32)
    kp[:11, 1] -= 60  # head and arms above the hips
    kp[13:, 1] += 60  # legs below
    return kp, np.full(17, 0.9, dtype=np.float32)


def test_umpire_and_spectators_are_not_players():
    W = TABLE_WIDTH_CM
    people = [
        person_at(-80, W / 2),  # near player
        person_at(TABLE_LENGTH_CM + 90, W / 2 + 20),  # far player
        person_at(TABLE_LENGTH_CM / 2, W + 150),  # umpire beside the net
        person_at(-60, W + 400),  # someone at the next table
        person_at(-300, W / 2 - 30),  # coach standing well behind the near player
    ]
    out = choose_players(0, 0.0, [p[0] for p in people], [p[1] for p in people], CAL)
    assert [p.player for p in out] == ["near", "far"]
    assert np.allclose(out[0].keypoints, people[0][0])
    assert np.allclose(out[1].keypoints, people[1][0])


def test_only_people_at_the_table_ends():
    W = TABLE_WIDTH_CM
    people = [person_at(TABLE_LENGTH_CM / 2, W + 150)]
    assert choose_players(0, 0.0, [p[0] for p in people], [p[1] for p in people], CAL) == []
