"""Turn a ball track into bounces, hits and rallies."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .ball import BallObservation
from .points import Point, classify_point
from .table import NET_X_CM, TableCalibration, zone_of


@dataclass
class Bounce:
    frame: int
    t: float
    x_px: float
    y_px: float
    x_cm: float
    y_cm: float
    side: str | None
    depth: str | None
    width: str | None
    strength: float = 0.0  # vertical velocity jump in px/s

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Hit:
    frame: int
    t: float
    x_px: float
    y_px: float
    end: str  # "near" or "far": which player's end the ball was struck from

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rally:
    index: int
    start_t: float
    end_t: float
    start_frame: int
    end_frame: int
    bounces: list[Bounce] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    point: Point = field(default_factory=Point)

    @property
    def shots(self) -> int:
        # Each shot crosses the net and lands once; hits can be missed by the tracker,
        # so take the larger of the two counts.
        return max(len(self.hits), len(self.bounces) - 1 if self.bounces else 0)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start_t": round(self.start_t, 3),
            "end_t": round(self.end_t, 3),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "duration_s": round(self.end_t - self.start_t, 3),
            "shots_estimate": self.shots,
            "length_group": "long" if self.shots >= 5 else "short",
            "point": self.point.to_dict(),
            "bounces": [b.to_dict() for b in self.bounces],
            "hits": [h.to_dict() for h in self.hits],
        }


def _segments(obs: list[BallObservation], fps: float, max_gap_s: float) -> list[list[BallObservation]]:
    segs: list[list[BallObservation]] = []
    max_gap = max(1, int(round(max_gap_s * fps)))
    for o in obs:
        if segs and o.frame - segs[-1][-1].frame <= max_gap:
            segs[-1].append(o)
        else:
            segs.append([o])
    return segs


def px_per_cm(cal: TableCalibration) -> float:
    c = cal.image_corners
    near = float(np.hypot(*(c[1] - c[0])))
    far = float(np.hypot(*(c[2] - c[3])))
    return (near + far) / 2 / 152.5


def _refine_kink(seg: list[BallObservation], i: int, k: int = 3) -> tuple[float, float]:
    """Sub-frame bounce position: where the incoming and outgoing paths meet.

    At 30 fps the ball travels 20 to 30 cm between frames, so the nearest frame can be well
    off the true landing spot. Straight lines through the frames before and after the bounce
    cross much closer to it.
    """
    o = seg[i]
    pre = [p for p in seg[max(0, i - k): i + 1] if not p.interpolated]
    post = [p for p in seg[i: i + k + 1] if not p.interpolated]
    if len(pre) < 2 or len(post) < 2:
        return o.x, o.y
    a0, a1 = np.array([pre[0].x, pre[0].y]), np.array([pre[-1].x, pre[-1].y])
    b0, b1 = np.array([post[0].x, post[0].y]), np.array([post[-1].x, post[-1].y])
    da, db = a1 - a0, b1 - b0
    m = np.array([da, -db]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return o.x, o.y
    t, _ = np.linalg.solve(m, b0 - a0)
    x, y = a0 + t * da
    step = max(np.hypot(*da) / max(1, len(pre) - 1), np.hypot(*db) / max(1, len(post) - 1))
    if np.hypot(x - o.x, y - o.y) > 1.5 * step:
        return o.x, o.y
    return float(x), float(y)


def detect_bounces(
    seg: list[BallObservation],
    cal: TableCalibration,
    fps: float,
    window: int | None = None,
    min_dv_cm_s: float = 180.0,
    max_dv_cm_s: float = 2500.0,
) -> list[Bounce]:
    """A bounce is a sharp upward kink in the ball's on-screen vertical motion over the table.

    Measured as the jump in vertical image velocity across the frame, in px/s, scaled by
    the table's size in the image so the threshold works at any resolution and zoom.
    """
    if window is None:
        window = max(2, int(round(fps / 30)))
    if len(seg) < 2 * window + 1:
        return []
    ys = np.array([o.y for o in seg], dtype=np.float64)
    ts = np.array([o.t for o in seg], dtype=np.float64)
    thresh = min_dv_cm_s * px_per_cm(cal)  # px/s
    max_dv = max_dv_cm_s * px_per_cm(cal)  # faster flips are tracking glitches, not bounces
    margin = 0.03 * float(np.ptp(cal.image_corners[:, 1]) + 1)

    dvs = np.full(len(seg), -np.inf)
    for i in range(window, len(seg) - window):
        dt_b = ts[i] - ts[i - window]
        dt_a = ts[i + window] - ts[i]
        if dt_b <= 0 or dt_a <= 0:
            continue
        vb = (ys[i] - ys[i - window]) / dt_b  # +: moving down the screen
        va = (ys[i + window] - ys[i]) / dt_a
        dvs[i] = vb - va  # a bounce flips the ball upwards: a large positive jump

    cands: list[tuple[float, int]] = []
    for i in range(window, len(seg) - window):
        dv = dvs[i]
        if dv < thresh or dv > max_dv or dv < dvs[i - 1] or dv < dvs[i + 1]:
            continue
        if not cal.contains_px(seg[i].x, seg[i].y, margin_px=margin):
            continue
        cands.append((dv, i))

    # Non-maximum suppression: at most one bounce per ~0.15 s.
    min_sep = max(1, int(0.15 * fps))
    chosen: list[int] = []
    for _, i in sorted(cands, reverse=True):
        if all(abs(seg[i].frame - seg[j].frame) >= min_sep for j in chosen):
            chosen.append(i)
    out = []
    for i in sorted(chosen):
        o = seg[i]
        bx, by = _refine_kink(seg, i)
        x_cm, y_cm = cal.to_table(np.array([[bx, by]]))[0]
        z = zone_of(float(x_cm), float(y_cm))
        out.append(
            Bounce(o.frame, o.t, bx, by, float(x_cm), float(y_cm), *(z if z else (None, None, None)),
                   strength=float(dvs[i]))
        )
    return out


def detect_hits(
    seg: list[BallObservation],
    cal: TableCalibration,
    fps: float,
    window: int | None = None,
    min_travel_cm: float = 15.0,
) -> list[Hit]:
    """A hit is a reversal of the ball's direction along the table's length.

    The ball is in the air, so its projected table coordinate is only approximate, but the
    sign of its motion along the length still flips when a player strikes it.
    """
    if window is None:
        window = max(3, int(round(fps / 10)))
    if len(seg) < 2 * window + 1:
        return []
    pts = cal.to_table(np.array([[o.x, o.y] for o in seg]))
    # The ball is in the air, so this is only approximate; clip points far off the plane.
    xs = np.clip(pts[:, 0].astype(np.float64), -200, 474)
    hits: list[Hit] = []
    i = window
    while i < len(seg) - window:
        before = xs[i] - xs[i - window]
        after = xs[i + window] - xs[i]
        is_turn = before * after < 0 and abs(before) >= min_travel_cm and abs(after) >= min_travel_cm
        # Turning point = the extreme of x within the window.
        local = xs[i - window : i + window + 1]
        extreme = xs[i] == (local.min() if before < 0 else local.max())
        if is_turn and extreme:
            o = seg[i]
            end = "near" if xs[i] < NET_X_CM else "far"
            if not hits or hits[-1].end != end:
                hits.append(Hit(o.frame, o.t, o.x, o.y, end))
                i += window
                continue
        i += 1
    return hits


def assign_bounces(bounces: list[Bounce], hits: list[Hit], tol_frames: int = 0) -> list[Bounce]:
    """Keep the bounces that fit rally structure.

    After a player strikes the ball it lands once on the opponent's half, so between two
    hits we keep the strongest bounce on the side opposite the hitter. Before the first
    detected hit (a serve, or a hit the tracker missed) we keep the strongest bounce per side.

    At 30 fps a return is often detected a few frames before the bounce that precedes it,
    so a bounce up to `tol_frames` after the next hit still counts for the earlier one.
    """
    if not hits:
        return bounces
    keep: list[Bounce] = []
    on_table = [b for b in bounces if b.side is not None]
    first = [b for b in on_table if b.frame < hits[0].frame]
    for side in ("near", "far"):
        c = [b for b in first if b.side == side]
        if c:
            keep.append(max(c, key=lambda b: b.strength))
    used = {id(b) for b in keep}
    for h, nxt in zip(hits, hits[1:] + [None]):
        end_f = nxt.frame + tol_frames if nxt else float("inf")
        target = "far" if h.end == "near" else "near"
        c = [b for b in on_table if h.frame < b.frame < end_f and b.side == target and id(b) not in used]
        if c:
            best = max(c, key=lambda b: b.strength)
            used.add(id(best))
            keep.append(best)
    return sorted(keep, key=lambda b: b.frame)


def build_rallies(
    obs: list[BallObservation],
    cal: TableCalibration,
    fps: float,
    max_gap_s: float = 1.0,
    min_bounces: int = 2,
) -> list[Rally]:
    rallies: list[Rally] = []
    for seg in _segments(obs, fps, max_gap_s):
        hits = detect_hits(seg, cal, fps)
        raw = detect_bounces(seg, cal, fps)
        bounces = assign_bounces(raw, hits, tol_frames=int(round(0.2 * fps)))
        # A failed return lands on the hitter's side. assign_bounces deliberately
        # omits it from legal landings, but it can still complete a point.
        point = classify_point(seg, hits, raw, cal, fps)
        terminal = int(point.reason == "own_side_bounce" and
                       all(b.frame != point.frame for b in bounces))
        if len(bounces) + terminal < min_bounces:
            continue
        # The rally runs from just before its first event to just after its last one;
        # stray detections at the ends of the segment are not part of play.
        pad = int(round(0.3 * fps))
        events = [b.frame for b in bounces] + [h.frame for h in hits]
        if point.frame is not None:
            events.append(point.frame)
        start_f = max(seg[0].frame, min(events) - pad)
        end_f = min(seg[-1].frame, max(events) + pad)
        rallies.append(
            Rally(
                index=len(rallies) + 1,
                start_t=start_f / fps,
                end_t=end_f / fps,
                start_frame=start_f,
                end_frame=end_f,
                bounces=bounces,
                hits=hits,
                point=point,
            )
        )
    return rallies
