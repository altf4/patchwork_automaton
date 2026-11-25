"""Bounded-memory neural traversal of complete large integer/payment domains."""
from dataclasses import replace

from ..backends.rustmage import domain_action
from ..core import Response
from . import payment_domains


def large(option):
    if option.kind=='finite':return False
    c=option.constraints
    if option.kind=='mana_payment':
        return payment_domains.menu(c,c.get('action_kind','PayCosts'))[1]
    if 'intervals' in c:return sum(i['maximum']-i['minimum']+1 for i in c['intervals'])>129
    if c.get('values') is not None:return len(c['values'])>129
    return c['maximum']-c.get('minimum',0)+1>129


def factored_response(encoder,obs,select,*,on_choice=None):
    """Return None for ordinary choices; otherwise select every factor neurally.

    select(encoded) returns a chosen candidate index. No strategic fallback or
    finite prefix is used. A prefix only contains this policy's prior choices.
    """
    domains=[o for o in obs.decision.options if o.kind!='finite']
    if not any(large(o) for o in domains):return None
    def choose_factor(options, **extra):
        encoded = encoder.encode(obs, choices=options, **extra)
        chosen = select(encoded)
        if on_choice is not None:
            on_choice(options, chosen, encoded)
        return chosen

    representative={
        'domain:x_choice':dict(kind='ChooseX',value=None),
        'domain:source_counter_choice':dict(kind='ChooseSourceCounterAmount',amount=None),
        'domain:target_amount':dict(kind='AllocateTargetAmount',amount=None),
        'domain:mana_lot_spend':dict(kind='ChooseManaLotSpend',amount=None),
        'domain:mana_payment':dict(kind='PayCosts',payment=[None]*6),
    }
    for option in domains:
        if option.kind=='mana_payment':
            representative[option.id]=dict(kind=option.constraints.get('action_kind','PayCosts'),
                                           payment=[None]*6)
        if option.id=='domain:damage_assignment':
            representative[option.id]=dict(kind='AssignDamage',target=option.constraints['target'],amount=None)
    kinds={representative[o.id]['kind'] for o in domains}
    finite=[o for o in obs.decision.options if o.kind=='finite'
            and o.constraints['action']['kind'] not in kinds
            and (o.constraints['action']['kind']!='Concede' or encoder.allow_concede)]
    choices=[(Response(o.id),o.constraints['action']) for o in finite]
    choices += [(Response(o.id),representative[o.id]) for o in domains]
    index=0 if len(choices)==1 else choose_factor(choices)
    if index<len(finite):return choices[index][0]
    option=domains[index-len(finite)];c=option.constraints

    def integer(lo,hi,action,field,*,position=0):
        if lo==hi:return lo
        maximum=hi-lo
        if maximum<=128:
            values=list(range(lo,hi+1))
            options=[(Response(option.id,v),dict(action,**{field:v})) for v in values]
            return values[choose_factor(options)]
        digits=len(str(maximum));prefix=0
        for digit_position in range(digits):
            place=10**(digits-digit_position-1)
            values=[d for d in range(10) if (prefix*10+d)*place<=maximum]
            options=[(Response(option.id,d),dict(action,**{field:d})) for d in values]
            pick=0 if len(values)==1 else choose_factor(options,
                context_extra=dict(number_digit=True,minimum=lo,maximum=hi,prefix=prefix,
                                   remaining_digits=digits-digit_position,position=digit_position),
                local_extra=[dict(digit=d,ordinal=d) for d in values])
            prefix=prefix*10+values[pick]
        return lo+prefix

    if option.kind=='mana_payment':
        def choose(actions,context,extras):
            options=[(Response(option.id,i),a) for i,a in enumerate(actions)]
            return choose_factor(options,context_extra=context,local_extra=extras)
        result=payment_domains.factors(c,c.get('action_kind','PayCosts'),choose)
    else:
        action=representative[option.id];field='value' if option.id=='domain:x_choice' else 'amount'
        if c.get('values') is not None:
            # Finite sets remain exact, even when large; no integer gaps invented.
            values=c['values'];options=[(Response(option.id,v),dict(action,**{field:v})) for v in values]
            result=values[choose_factor(options)]
        else:
            intervals=c.get('intervals') or [dict(minimum=c.get('minimum',0),maximum=c['maximum'])]
            if len(intervals)>1:
                options=[(Response(option.id,i),dict(action,**{field:r['minimum']})) for i,r in enumerate(intervals)]
                interval=intervals[choose_factor(options)]
            else:interval=intervals[0]
            result=integer(interval['minimum'],interval['maximum'],action,field)
    domain_action(option,result)  # Validate the final assembled response.
    return Response(option.id,result)
