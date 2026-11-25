"""Deterministic traversal of current mana domains, shared by replay and policy.

This never searches for future mana. A factor sees only already chosen colors
and digits. The six-color domain is validated again before returning an action.
"""
from itertools import islice

LIMIT=129


def allocations(domain):
    required=domain['required'];available=domain['available']
    if any(a<r for a,r in zip(available,required,strict=True)):return
    def visit(i,left,prefix):
        if i==6:
            if left==0:yield prefix
            return
        capacity=sum(available[j]-required[j] for j in range(i+1,6))
        for extra in range(max(0,left-capacity),min(left,available[i]-required[i])+1):
            yield from visit(i+1,left-extra,prefix+[required[i]+extra])
    yield from visit(0,domain['generic'],[])


def menu(domain,kind='PayCosts'):
    values=list(islice(allocations(domain),LIMIT+1))
    if len(values)>LIMIT:return [dict(kind=kind,payment=[None]*6)],True
    return [dict(kind=kind,payment=p) for p in values],False


def factors(domain,kind,choose):
    """choose(actions, context, extras) returns a factor index, never a value."""
    values=[];generic=domain['generic']
    for color in range(6):
        required=domain['required'][color]
        capacity=sum(hi-lo for lo,hi in zip(domain['required'][color+1:],domain['available'][color+1:],strict=True))
        lo=required+max(0,generic-capacity)
        hi=required+min(generic,domain['available'][color]-required)
        if lo>hi:raise ValueError('Unpayable domain')
        def action(amount):return dict(kind=kind,payment=values+[amount]+[None]*(5-color))
        if lo==hi:value=lo
        elif hi-lo<LIMIT:
            amounts=list(range(lo,hi+1))
            context=dict(minimum=lo,maximum=hi,group_index=color,selected_count=color)
            value=amounts[choose([action(v) for v in amounts],context,[{} for _ in amounts])]
        else:
            maximum=hi-lo;digits=len(str(maximum));prefix=0
            for position in range(digits):
                place=10**(digits-position-1)
                amounts=[d for d in range(10) if (prefix*10+d)*place<=maximum]
                context=dict(number_digit=True,minimum=lo,maximum=hi,prefix=prefix,
                             remaining_digits=digits-position,position=position,
                             group_index=color,selected_count=color)
                pick=0 if len(amounts)==1 else choose([action(d) for d in amounts],context,
                                                     [dict(digit=d,ordinal=d) for d in amounts])
                prefix=prefix*10+amounts[pick]
            value=lo+prefix
        values.append(value);generic-=value-required
    if generic!=0:raise ValueError('Incomplete mana allocation')
    return values
