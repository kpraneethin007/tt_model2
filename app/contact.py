"""Audio onset hypotheses on a 5 ms hop. No audio-only event is attributed."""
import subprocess
import numpy as np


def transients(samples, start=0., rate=16000):
    n,hop=rate//50,rate//200
    if len(samples)<n+hop*5:
        return []
    window=np.hanning(n)
    frames=np.lib.stride_tricks.sliding_window_view(samples,n)[::hop]
    power=np.abs(np.fft.rfft(frames*window,axis=1))
    flux=np.maximum(np.diff(np.log1p(power),axis=0),0).mean(1)
    med=np.median(flux)
    threshold=max(.015,med+5*np.median(abs(flux-med)))
    peaks=[]
    for i in np.flatnonzero(flux>threshold):
        if flux[i]<max(flux[max(0,i-8):i+9]) or (peaks and i-peaks[-1]<9):
            continue
        peaks.append(i)
    events=[]
    for i in peaks:
        spectrum=power[i+1]
        centroid=np.average(np.fft.rfftfreq(n,1/rate),weights=spectrum)
        events.append(dict(t=round(start+((i+1)*hop+n/2)/rate,4),
                           flux=round(float(flux[i]),4),centroid_hz=round(float(centroid),1)))
    return events


def extract(path,start,duration):
    try:
        raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-ss',str(start),'-i',str(path),
            '-map','0:a:0','-ac','1','-ar','16000',
            '-af',f'aresample=async=1:first_pts=0,atrim=duration={duration},asetpts=PTS-STARTPTS','-f','f32le','-'],timeout=60,stderr=subprocess.DEVNULL)
    except (OSError,subprocess.SubprocessError):
        return None
    if not raw:
        return None
    return transients(np.frombuffer(raw,'<f4'),start)


def attribute(events,peaks,ball,bounces):
    result=[]
    for event in events or []:
        t=event['t']
        nearby=[p for p in peaks if abs(p['t']-t)<.1]
        impact=any(abs(b-t)<.055 for b in bounces)
        measured=any(abs(b['t']-t)<.065 and not b.get('interpolated') for b in ball)
        label='unassigned'
        if len(nearby)==1 and not impact:
            label='possible_racket'
        elif impact and measured and not nearby:
            label='possible_bounce'
        result.append(dict(event,label=label,player=nearby[0]['player'] if label=='possible_racket' else None,
                           support='audio + motion + ball' if label=='possible_racket' and measured else
                           'audio + motion' if label=='possible_racket' else
                           'audio + ball' if label=='possible_bounce' else 'ambiguous or unrelated'))
    return result
