from fastapi import APIRouter,HTTPException
from pydantic import BaseModel,Field
from typing import Literal
from .routes_jobs import JOBS
from .coach_ai import answer,knowledge

router=APIRouter()


class Question(BaseModel):
    question:str=Field(min_length=1,max_length=500)
    player:Literal['near','far']
    index:int|None=Field(default=None,ge=0)
    previous:str|None=None
    comparable:bool=False


def evidence(job):
    report=JOBS.status(job).get('result',{}).get('intelligence')
    if not report:
        raise HTTPException(422,'No motion report for this job.')
    return report


@router.get('/api/coach/library')
def library():
    return knowledge()


@router.post('/api/coach/{job}')
def chat(job:str,q:Question):
    report=evidence(job)
    previous=evidence(q.previous) if q.previous else None
    if previous and (not q.comparable or q.previous==job or previous.get('view')!=report.get('view')):
        raise HTTPException(422,'Confirm a different recording of the same player, camera and conditions.')
    return answer(report,q.question,q.player,q.index,previous)
