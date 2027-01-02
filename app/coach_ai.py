"""Retrieval from measured data, general practice notes and local reviewed references."""
from statistics import median, pstdev
from math import isfinite

# Only the general topics have research citations. These are not treatment thresholds.
TOPICS = {
    'stance': ('Stance and steps','Does the stance change between repetitions?',
               'Shadow a short side step, pause in the ready position and repeat on the other side.',
               'Wide emergency reaches may need a different base.','stance_torso',
               'https://doi.org/10.3390/app10155203'),
    'body': ('Body coordination','Does elbow motion change between swings?',
             'Alternate slow shadow swings and a pause to review your start and finish.',
             'A single view cannot measure axial rotation or power.','elbow_deg',
             'https://doi.org/10.3390/bioengineering9080336'),
    'footwork': ('Footwork patterns','Are different step patterns being compared?',
                 'Mark two positions. Practise one step to a close feed and a chasse to a wider feed separately.',
                 'Different footwork patterns load the lower limbs differently. Compare the same pattern.',
                 'stance_torso','https://doi.org/10.7717/peerj.12481'),
    'cross_step': ('Cross-step and chasse','Does the selected step fit the distance?',
                 'Shadow a wide movement with a pause, then repeat at a shorter distance.',
                 'Projected joint angles cannot establish ground reaction forces.',
                 'left_knee_deg','https://doi.org/10.3791/62571'),
    'recovery': ('Recovery','Is the next movement starting before the reset?',
                 'Shadow one swing and return to a marked ready position before a second feed.',
                 'A change of placement may require a different ready position.','recovery_s',None),
}
PRACTICE = {
    'drive': ('Repeatable swing length','Alternate two controlled crosscourt drives with a ready pause.','A fast counter may need a shorter action.'),
    'loop': ('Timing of the upward swing','Use a consistent feed and alternate a shadow loop with an easy fed loop.','Incoming spin changes the appropriate path.'),
    'smash': ('Balance after the finish','Practise placing a high feed at moderate speed and reset before adding power.','Do not force a high finish on a low feed.'),
    'push': ('Control of return length','Alternate short and deep pushes to marked targets on a consistent feed.','A deep push can be intentional.'),
    'block': ('Repeatability of the preparation','Block a predictable feed to one target and reset the racket between feeds.','An active block can use more motion.'),
    'flick': ('Timing of the step out','Shadow a short step in, a compact flick and a return step.','Longer feeds may call for a different shot.'),
    'serve': ('Repeatability of the setup','Record five serves to one target and compare the initial position.','Deliberate variation can be tactical.'),
    'chop': ('Control of depth','Return a predictable slow loop to a deep target with a pause after each chop.','Emergency defensive strokes can differ.'),
    'lob': ('Recovery space','With enough clearance, practise a high return followed by a balanced reset.','Court boundaries may limit retreat.'),
}


# Original practice prompts, pending coach review. These never define thresholds.
TOPICS.update({
    'early_setup': ('Preparation timing', 'Does the starting position drift between feeds?',
        'Have a partner call ready, then feed one slow ball. Pause the replay at each call and compare your starting position.',
        'An irregular feed changes the time available.', 'preparation_s', None),
    'short_return': ('Short-ball recovery', 'Is the return step completed before the next feed?',
        'Alternate a short touch and a pause at your starting mark. Add a deeper feed only when you can reset comfortably.',
        'A second short ball may require staying near the table.', 'recovery_s', None),
    'elbow_space': ('Contact spacing', 'Does the elbow path change as the ball approaches the body?',
        'Mark two receiving lanes. Play a slow drive from each and review the elbow path separately for each lane.',
        'A body shot can require a deliberately different elbow path.', 'elbow_deg', None),
    'finish': ('Finish and reset', 'Does a longer finish delay the next action?',
        'Compare a single controlled drive with a two-ball sequence. Freeze after each first drive and check the finish.',
        'A finishing shot can involve a longer swing.', 'wrist_height_torso', None),
    'transition': ('Changing sides', 'Does the switch between sides change your preparation?',
        'Play a forehand, pause in neutral, then a backhand to the same target. Record the transition in both directions.',
        'A pivot changes the footwork and should be reviewed separately.', 'duration_s', None),
    'placement': ('Placement control', 'Does movement vary when changing targets?',
        'Mark two large targets. Play three controlled drives to one target, then three to the other. Count target hits yourself.',
        'Placement accuracy requires observed landing positions.', 'shoulder_deg', None),
    'trunk': ('Trunk inclination', 'Does your projected torso lean change on similar feeds?',
        'Use a side camera and a comfortable standing start. Shadow the movement twice, then compare it with a slow feed.',
        'A camera tilt or a change in ball height affects this projection.', 'trunk_lean_deg', None),
    'height': ('Ball height adjustment', 'How does the wrist path change with feed height?',
        'Ask for a sequence of easy low feeds, pause, then repeat with higher feeds. Compare paths within each sequence.',
        'Different heights normally require different paths.', 'wrist_height_torso', None),
    'serve_reset': ('Serve and third ball', 'Can you prepare for the return after serving?',
        'Serve to a marked zone. Ask for a predictable return and play a controlled third ball. Review the transition after the serve.',
        'An unexpected return changes the required preparation.', 'recovery_s', None),
    'tempo': ('Rhythm and timing', 'Does the movement duration vary at a steady feed rate?',
        'Count aloud with a partner during predictable feeds. Repeat without counting at the same pace and compare timing spread.',
        'Deliberately changing pace is a tactical choice.', 'duration_s', None),
})

def knowledge():
    rows=[]
    for key,(title,question,drill,exception,metric,source) in TOPICS.items():
        rows.append(dict(id=key,technique=title,review_question=question,drill=drill,
                         exception=exception,metric=metric,source=source,hand=None,stroke=None))
    for stroke,(topic,drill,exception) in PRACTICE.items():
        for hand in ('forehand','backhand'):
            rows.append(dict(id=hand+'_'+stroke,hand=hand,stroke=stroke,technique=hand+' '+stroke,
                             review_question=topic,drill=f'Use the {hand} side. '+drill,
                             exception=exception,metric='duration_s',source=None))
    for row in rows:
        if row['stroke']=='loop':
            doi='10.1080/02640414.2015.1069377' if row['hand']=='backhand' else '10.23736/s0022-4707.16.06104-1'
            row['source']='https://doi.org/'+doi
        if row['stroke']=='drive':
            row['source']='https://doi.org/10.3390/s21248303'
            row['exception']+=' Research context covers topspin drives with wearable sensors.'
        row.update(approval='pending',reference_animation=None,
                   evidence='research context only' if row['source'] else 'unvalidated practice suggestion',
                   applicable='Controlled repetition with a comparable feed and view',
                   possible_mistake='Unreviewed. '+row['review_question'],drill_id=row['stroke'] or row['id'])
    return rows


def compare_reference(shot,references):
    """References come only from a server-controlled review file, never a user upload."""
    if shot.get('view','unknown')=='unknown' or shot['stroke'] in ('unknown','non_stroke') or shot['hand']=='unknown':
        return None
    for ref in references:
        if (ref.get('approval')!='approved' or not all(ref.get(k) for k in
            ('review_id','coach','source','reference_animation','drill','why','correction','view'))
            or ref['view']!=shot.get('view') or ref.get('stroke')!=shot['stroke']
            or ref.get('hand')!=shot['hand']):
            continue
        metric=ref.get('metric')
        observed=shot['metrics'].get(metric)
        if not observed or observed['samples']<3 or shot['wrist_coverage']<.8:
            continue
        value=observed['max']-observed['min']
        low,high=ref['range']
        if not (isfinite(low) and isfinite(high) and 0<=low<=high):
            continue
        direction='below' if value<low else 'above' if value>high else None
        if direction and ref.get('direction')==direction:
            return dict(metric=metric,observed_range=round(value,2),reference_range=[low,high],
                        **{k:ref[k] for k in ('correction','why','drill','source','reference_animation','review_id')})
    return None


def summary(shots):
    usable=[s for s in shots if s['wrist_coverage']>=.75]
    out=dict(candidates=len(shots),usable=len(usable))
    for key in ('duration_s','recovery_s'):
        values=[s[key] for s in usable if s.get(key) is not None]
        if len(values)>=3:
            out[key]=dict(median=round(median(values),3),sd=round(pstdev(values),3),n=len(values))
    return out


def answer(report,question,player,index=None,prior=None):
    text=question.lower()
    hand=next((h for h in ('backhand','forehand') if h in text),None)
    stroke=next((s for s in PRACTICE if s in text),None)
    topic='recovery' if 'recover' in text or 'slow' in text else 'stance' if any(
        t in text for t in ('foot','knee','stance','balance')) else 'body'
    if 'footwork' in text:
        topic='footwork'
    lesson=next(k for k in knowledge() if k['id']==(hand+'_'+stroke if hand and stroke else topic))
    rows=[s for s in report['shots'] if s['player']==player]
    if index is not None:
        rows=rows[index:index+1]
    selected=[s for s in rows if (not hand or s['hand']==hand) and (not stroke or s['stroke']==stroke)]
    lines=[f"{len(rows)} movement candidate{'s' if len(rows)!=1 else ''} in this selection."]
    if (hand or stroke) and not selected:
        lines.append('No matching classified strokes. I cannot attribute a cause to this shot type.')
    if 'spin' in text:
        spins=[s['spin'] for s in selected if s['spin']!=['unknown']]
        lines.append(f'Probable spin labels: {spins}' if spins else 'Spin is unknown. No verified spin prediction is available.')
    if selected:
        s=selected[0]
        lines.append(f"At {s['t']:.2f} s the {s['arm']} arm showed a projected movement peak.")
        labels={'stance_torso':'Ankle separation in projected torso lengths',
                'elbow_deg':'Elbow angle in degrees','left_knee_deg':'Left knee angle in degrees',
                'right_knee_deg':'Right knee angle in degrees',
                'shoulder_deg':'Projected upper arm angle to the torso in degrees',
                'trunk_lean_deg':'Projected trunk inclination from vertical in degrees',
                'wrist_height_torso':'Wrist height above the hips in projected torso lengths',
                'racket_reach_torso':'Racket distance from the wrist in projected torso lengths'}
        for k,m in s['metrics'].items():
            lines.append(f"{labels.get(k,k)} ranged from {m['min']} to {m['max']} across {m['samples']} samples.")
        if s.get('correction'):
            c=s['correction']
            return dict(message=' '.join(lines+[c['correction'],c['why']]),drill=c['drill'],
                        source=c['source'],status='reviewed rule '+c['review_id'])
        stats=summary(selected)
        for k in ('duration_s','recovery_s'):
            if k in stats:
                m=stats[k]
                lines.append(f"{k.replace('_s','')} median {m['median']} s, standard deviation {m['sd']} s ({m['n']} intervals).")
        if topic=='recovery' and 'recovery_s' not in stats:
            lines.append('There are too few observed wrist returns to assess recovery consistency.')
        if prior:
            other=summary([q for q in prior['shots'] if q['player']==player and
                           (not hand or q['hand']==hand) and (not stroke or q['stroke']==stroke)])
            key='recovery_s' if topic=='recovery' else 'duration_s'
            if key in other and key in stats:
                delta=stats[key]['median']-other[key]['median']
                lines.append(f'Current minus prior median {key.replace("_s","")} is {delta:+.3f} s. This alone cannot establish improvement.')
            else:
                lines.append('Insufficient comparable observations for a trend.')
    if not selected:
        lines.append('No reliable evidence for a personal correction. Use a stable side view and record several repetitions.')
        if hand and not stroke:
            lines.append('For a '+hand+' review, mark the stroke type and compare the same feed and camera view.')
    if topic=='recovery':
        lines.append('A wrist return is only a timing cue. Readiness for the next ball also depends on footwork.')
    lines.append('No supported personal diagnosis. '+lesson['exception'])
    return dict(message=' '.join(lines),drill=lesson['drill'],source=lesson['source'],
                status=lesson['evidence']+' · coach review pending')
