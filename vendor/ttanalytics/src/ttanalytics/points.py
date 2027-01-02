"""Conservative point hypotheses for singles, indexed by calibrated table end."""
from dataclasses import dataclass

import numpy as np

from .table import NET_X_CM, TABLE_LENGTH_CM, TABLE_WIDTH_CM

OTHER = {"near": "far", "far": "near"}


@dataclass(frozen=True)
class Point:
    reason: str = "unclear_ending"
    winner: str | None = None
    frame: int | None = None

    def to_dict(self):
        return {
            "status": "estimated" if self.winner else "unknown",
            "winner": self.winner, "loser": OTHER.get(self.winner),
            "reason": self.reason, "evidence_frame": self.frame,
            "players": {end: ("unknown" if not self.winner else
                              "won" if end == self.winner else "lost") for end in OTHER},
        }


def classify_point(track, hits, bounces, cal, fps):
    """Use raw bounces before rally summarization removes possible second bounces.

    All timing and distance gates are heuristics. Loss of tracking alone never
    implies a miss. The first hit could be a serve, so require a preceding play.
    """
    if len(hits) < 2 or fps <= 0:
        return Point("insufficient_exchange")
    previous, hit = hits[-2:]
    if hit.end not in OTHER or previous.end != OTHER[hit.end]:
        return Point("ambiguous_hits")
    incoming = [b for b in bounces if previous.frame < b.frame < hit.frame]
    if not incoming or incoming[-1].side != hit.end:
        return Point("missing_incoming_bounce")
    # A missed hit or an earlier double bounce makes the last striker
    # unreliable. Allow the two different landings of an opening serve.
    if len(incoming) > 1 and not (len(hits) == 2 and len(incoming) == 2
                                  and incoming[0].side == previous.end):
        return Point("conflicting_bounces")
    tail = [b for b in bounces if b.frame >= hit.frame]
    if not tail or len(tail) > 2:
        return Point()
    first = tail[0]
    if not .09 <= (first.frame-hit.frame)/fps <= 1.2:
        return Point("ambiguous_timing")
    for b in tail:
        if (b.side not in OTHER or abs(b.x_cm-NET_X_CM) < 4 or
                not 2 < b.x_cm < TABLE_LENGTH_CM-2 or not 2 < b.y_cm < TABLE_WIDTH_CM-2):
            return Point("ambiguous_landing")
    direct = [o for o in track if o.frame >= incoming[-1].frame and not o.interpolated]
    frames = {o.frame for o in direct}
    if not {incoming[-1].frame, hit.frame, *(b.frame for b in tail)} <= frames:
        return Point("missing_observations")
    # Require support after the last event and reject fragmented tracks.
    if (direct[-1].frame-tail[-1].frame < max(2, round(.07*fps)) or
            any(b.frame-a.frame > max(2, round(.065*fps)) for a,b in zip(direct,direct[1:]))):
        return Point("incomplete_track")
    receiver = OTHER[hit.end]
    if first.side == hit.end:
        # The detector can timestamp an incoming bounce up to 0.2 s late
        # (see assign_bounces). Do not turn that uncertainty into a fault.
        if (first.frame-hit.frame)/fps <= .2:
            return Point("ambiguous_timing")
        if len(tail) == 1:
            return Point("own_side_bounce", receiver, first.frame)
        return Point("conflicting_bounces")
    if len(tail) == 2:
        second = tail[1]
        if second.side == receiver and .16 <= (second.frame-first.frame)/fps <= .9:
            return Point("double_bounce", hit.end, second.frame)
        return Point("conflicting_bounces")

    # A projected exit needs a sustained outward track well past the end line.
    # A single camera cannot establish actual depth or rule out a late return.
    after = [o for o in direct if o.frame >= first.frame]
    if len(after) < 4 or not .20 <= (after[-1].frame-first.frame)/fps <= 1.2:
        return Point("unresolved_return")
    xy = cal.to_table(np.array([[o.x,o.y] for o in after]))
    x = xy[:,0] if receiver == "far" else TABLE_LENGTH_CM-xy[:,0]
    if (np.isfinite(xy).all() and np.all(x[-3:] > TABLE_LENGTH_CM+35)
            and np.all(np.abs(xy[:,1]-TABLE_WIDTH_CM/2) < TABLE_WIDTH_CM)
            and np.all(np.diff(x) >= -6) and np.all(np.diff(x) <= 2000*np.diff([o.frame for o in after])/fps)):
        return Point("projected_exit", hit.end, after[-1].frame)
    return Point("unresolved_return")
