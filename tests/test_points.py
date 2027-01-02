"""Controlled event sequences test the scoring rules, not real-world accuracy."""
import pytest
from ttanalytics import events
from ttanalytics.ball import BallObservation
from ttanalytics.events import Hit, Bounce, Rally
from ttanalytics.points import classify_point
from ttanalytics.table import TableCalibration

CAL = TableCalibration.from_string("0,0;0,152.5;274,152.5;274,0")


def sequence(hitter="near", ending="double"):
    other = "far" if hitter == "near" else "near"

    def x(value):
        return value if hitter == "near" else 274-value

    def bounce(frame, pos, side):
        return Bounce(frame, frame/30, x(pos), 70, x(pos), 70, side, None, None)

    hits = [Hit(1, 1/30, x(260), 70, other), Hit(12, .4, x(5), 70, hitter)]
    bounces = [bounce(8, 40, hitter)]
    if ending == "own":
        bounces.append(bounce(20, 110, hitter))
    else:
        bounces.append(bounce(20, 170, other))
        if ending == "double":
            bounces.append(bounce(28, 235, other))
    step = 17 if ending == "exit" else 8
    track = [BallObservation(i, i/30, x(170+(i-20)*step), 70, .9) for i in range(33)]
    return track, hits, bounces


@pytest.mark.parametrize("hitter", ["near","far"])
@pytest.mark.parametrize("ending", ["own","double","exit"])
def test_estimated_results_are_opposites(hitter, ending):
    result = classify_point(*sequence(hitter, ending), CAL, 30).to_dict()
    assert result["status"] == "estimated"
    assert result["players"][hitter] == ("lost" if ending=="own" else "won")
    assert result["players"][result["loser"]] == "lost"
    assert result["players"][result["winner"]] == "won"


@pytest.mark.parametrize("case", ["gap","serve","truncated","interpolated","reversal","contradiction"])
def test_ambiguous_endings(case):
    track, hits, bounces = sequence(ending="exit" if case=="reversal" else "double")
    if case=="gap":
        del track[14:18]
    if case=="serve":
        hits.pop(0)
    if case=="truncated":
        track=track[:29]
    if case=="interpolated":
        track[20]=BallObservation(20,20/30,170,70,.5,True)
    if case=="reversal":
        track[-1]=BallObservation(32,32/30,320,70,.9)
    if case=="contradiction":
        bounces[-1].side="near"
    point=classify_point(track,hits,bounces,CAL,30).to_dict()
    assert point["winner"] is point["loser"] is None
    assert point["players"]=={"near":"unknown","far":"unknown"}


def test_raw_terminal_bounce_survives_event_filter(monkeypatch):
    track, hits, bounces=sequence()
    monkeypatch.setattr(events,"detect_hits",lambda *args:hits)
    monkeypatch.setattr(events,"detect_bounces",lambda *args:bounces)
    rally,=events.build_rallies(track,CAL,30)
    assert rally.point.reason=="double_bounce"
    assert len(rally.bounces)==2 and rally.end_frame>=28
    assert rally.to_dict()["point"]["players"]=={"near":"won","far":"lost"}


@pytest.mark.parametrize("n,kind",[(4,"short"),(5,"long")])
def test_length_boundary(n,kind):
    rally=Rally(1,0,3,0,90,hits=[Hit(i,i/30,0,0,"near") for i in range(n)])
    assert rally.to_dict()["length_group"]==kind


@pytest.mark.parametrize("reverse", [False, True])
def test_trajectory_to_two_player_results(reverse):
    """Drive hit and bounce detection with a known piecewise-linear path."""
    import numpy as np
    track = []
    for i in range(47):
        x = np.interp(i, [0,8,22,32,40,46], [90,270,5,172,239,272])
        y = 100 - min(abs(i-k) for k in [4,17,32,40])*8
        track.append(BallObservation(i, i/30, 274-x if reverse else x, y, .9))
    rally, = events.build_rallies(track, CAL, 30)
    output = rally.to_dict()
    assert output["point"]["winner"] == ("far" if reverse else "near")
    assert output["point"]["reason"] == "double_bounce"
    assert output["length_group"] == "short"


def test_unknown_excluded_from_summary_scores():
    from types import SimpleNamespace
    from ttanalytics.analyze import AnalysisResult
    from ttanalytics.points import Point
    info = SimpleNamespace(path="synthetic", fps=30, width=640, height=360)
    rallies = [Rally(1,0,1,0,30,point=Point("double_bounce","near",27)),
               Rally(2,2,3,60,90)]
    summary = AnalysisResult(info,91,1,[],rallies).summary()["rallies"]
    assert summary["unknown_points"] == 1
    assert summary["estimated_points"] == {"near":{"won":1,"lost":0},"far":{"won":0,"lost":1}}
    assert summary["short"] == 2 and summary["long"] == 0


@pytest.mark.parametrize('end', ['near', 'far'])
def test_failed_return_counts_without_extra_legal_bounce(monkeypatch, end):
    track, hits, raw = sequence(end, 'own')
    monkeypatch.setattr(events, 'detect_hits', lambda *args: hits)
    monkeypatch.setattr(events, 'detect_bounces', lambda *args: raw)
    rally, = events.build_rallies(track, CAL, 30)
    assert rally.point.to_dict()['loser'] == end
    assert rally.end_frame >= raw[-1].frame
    assert len(rally.bounces) == 1
    assert not events.build_rallies(track, CAL, 30, min_bounces=3)


def test_late_bounce_and_prior_double_bounce_are_ambiguous():
    from dataclasses import replace
    track, hits, raw = sequence(ending='own')
    late = replace(raw[1], frame=16, t=16/30)
    assert classify_point(track, hits, [raw[0], late], CAL, 30).winner is None
    extra = replace(raw[0], frame=3, t=.1)
    assert classify_point(track, hits, [extra, *raw], CAL, 30).winner is None
