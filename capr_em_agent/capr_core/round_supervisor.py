"""LLM round-level operational diagnostics.

No LLM output can change property thresholds, chemical objectives, generator type,
CAPR scores or the paper feedback protocol.  Suggestions are logged with status;
only user-enabled bounded batch sizes may affect later fast sampling.  The
scientific rules remain deterministic and user-controlled.
"""
from __future__ import annotations

import json
import os

from .llm_policy import LLMPolicy

SUPERVISOR_PROMPT = '''You audit an ongoing computational workflow. Reply with one JSON object:
{"notes":"brief evidence-based observation", "workflow_issue":"none|low_yield|stalled|runtime|uncertain",
 "suggested_next_batch_size":null, "suggested_temperature":null,
 "suggested_generator":null, "suggested_preference":null, "suggested_pause":false}.
You may propose a bounded change to next batch size (integer 100..10000)
and sampling temperature (float 0.70..1.30) to address yield/stagnation.
These are sampling policy suggestions, not new scientific objectives. Do not
apply changes to chemistry, property thresholds, ranking preferences,
objective weights, or generator architecture. You MAY recommend a different
preference or generator for a SEPARATE HUMAN-CONFIRMED RUN, never apply it
inside this run. Do not
claim the run is scientifically validated. Return JSON only.'''


def advise_round(cfg, round_metrics:dict, *, enabled:bool=False, allow_batch_adjust:bool=False,client=None):
    report={'status':'disabled','suggestion':None,'applied':None,'error':None}
    if not enabled:return report
    llm=client if client is not None else LLMPolicy(enabled=True,base_url=os.environ.get('LLM_BASE_URL','https://api.deepseek.com'))
    if not getattr(llm,'available',False):
        report['status']='unavailable_no_key';return report
    # Send aggregate workflow diagnostics only, never structures, full candidate list or secrets.
    summary={'generator':str(cfg.generation_method),'round_or_batch':round_metrics.get('batch',round_metrics.get('round')),
             'raw_attempts':round_metrics.get('raw_attempts',round_metrics.get('raw_generated')),
             'valid_unique':round_metrics.get('new_unique_valid',round_metrics.get('novel_predicted')),
             'feasible_count':round_metrics.get('new_feasible',round_metrics.get('ranked')),
             'cumulative_feasible':round_metrics.get('accumulated_feasible'),
             'batch_size':int(round_metrics.get('next_batch_size',cfg.batch_size or 500)),
             'sampling_temperature':float(round_metrics.get('sampling_temperature',1.0)),
             'workflow_mode':str(getattr(cfg,'execution_mode','fast'))}
    try:
        content=llm._chat_completion([{'role':'system','content':SUPERVISOR_PROMPT},
                                     {'role':'user','content':json.dumps(summary)}],json_mode=True)
        raw=llm.parse_json(content)
        proposed=raw.get('suggested_next_batch_size')
        size=None
        if type(proposed) is int and 100<=proposed<=10000:
            size=int(proposed)
        suggested_temperature=raw.get('suggested_temperature')
        temp=None
        if type(suggested_temperature) in (float,int) and not isinstance(suggested_temperature,bool):
            import math
            if math.isfinite(float(suggested_temperature)) and 0.70<=float(suggested_temperature)<=1.30:
                temp=round(float(suggested_temperature),3)
        advisory_generator=raw.get('suggested_generator')
        if advisory_generator not in ('rnn','vae','transformer'):advisory_generator=None
        advisory_preference=raw.get('suggested_preference')
        if advisory_preference not in ('Dv_preferred','Balanced','Tdec_preferred'):advisory_preference=None
        report['suggestion']={'notes':str(raw.get('notes',''))[:400],
                              'workflow_issue':str(raw.get('workflow_issue','uncertain'))[:60],
                              'next_batch_size':size,'next_temperature':temp,
                              'suggested_generator_for_new_run':advisory_generator,
                              'suggested_preference_for_new_run':advisory_preference,
                              'pause_recommended':raw.get('suggested_pause') is True}
        report['status']='suggested'
        if allow_batch_adjust:
            applied={}
            if getattr(cfg,'execution_mode','fast')=='fast' and size is not None:
                applied['next_batch_size']=size
            if temp is not None:
                applied['next_temperature']=temp
            if applied:
                report['applied']=applied
                report['status']='bounded_sampling_policy_adjusted'
    except Exception as exc:
        report['status']='llm_error';report['error']=str(exc)[:500]
    return report
