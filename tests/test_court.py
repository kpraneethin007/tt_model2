"""Regression checks for the two-player replay, independent of private video."""
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest

from app.court import game_report


def fixture():
    xy = np.zeros((17, 2))
    xy[[5, 6, 8, 10, 11, 12]] = [[10,20],[40,20],[62,50],[84,42],[10,90],[40,90]]
    poses = [NS(t=2, frame=60, player=side, keypoints=xy.copy(), scores=np.ones(17))
             for side in ('near', 'far')]
    result = NS(info=NS(width=400,height=200,fps=30), poses=poses, frames_processed=30,
                homographies={60:np.eye(3), 61:None})
    opts = NS(corners='50,50;50,150;350,150;350,50', start_s=2, max_s=1, stabilize=True)
    return result, opts


def test_replay_projection_and_missing_alignment():
    result, opts = fixture()
    report = game_report(None, result, opts)
    assert report['maps'] == {'0':np.eye(3).tolist()}
    assert np.allclose(report['net'], [[200,50],[200,150]])
    assert all(x>200 for x,y in report['targets']['near'])
    assert all(x<200 for x,y in report['targets']['far'])
    assert 'joints' not in report['players']['near'][0]


def test_low_confidence_and_missing_opponent():
    result, opts = fixture()
    result.poses[0].scores[10] = .1
    assert game_report(None,result,opts)['players']['near'][0]['xy'][10] is None
    result.poses[1].scores[11] = .1
    assert game_report(None,result,opts) is None


@pytest.mark.skipif(not shutil.which('node'), reason='Node unavailable')
def test_counterfactual_is_separate_and_preserves_lengths():
    root = Path(__file__).resolve().parents[1]/'app/static'
    js = '\n'.join((root/name).read_text() for name in ('coaching.js','court.js'))
    js += '\nconst court='+json.dumps(game_report(None,*fixture()))+';\n'
    js += """
    const assert=require('node:assert/strict');
    const row=court.players.near[0];
    row.racket={arm:'right',head:[90,40]};
    const before=JSON.stringify(court);
    const plan=t=>CourtReplay.proposal(court,'near','right',2,18,t,.4,.5);
    const p=plan(4), moved=p.adjust(row);
    assert.deepEqual(moved,plan(0).adjust(row));
    assert.deepEqual(p.path(0),moved.racket.head);
    assert.deepEqual(p.path(1),court.targets.near[4]);
    assert.notDeepEqual(row.xy[10],moved.xy[10]);
    const length=(r,a,b)=>Math.hypot(...r.xy[a].map((x,i)=>x-r.xy[b][i]));
    for(const [a,b] of [[6,8],[8,10]])
      assert(Math.abs(length(row,a,b)-length(moved,a,b))<1e-8);
    assert.equal(JSON.stringify(court),before);
    assert.equal(CourtReplay.proposal(court,'near','right',4,18,0,.4,.5),null);
    row.xy[10]=null;
    assert.equal(plan(0),null);
    assert.deepEqual(CourtReplay.project([3,4],[[1,0,2],[0,1,6],[0,0,1]]),[5,10]);
    assert.equal(CourtReplay.project([1,2],null),null);
    """
    subprocess.run(['node'],input=js,text=True,check=True)
