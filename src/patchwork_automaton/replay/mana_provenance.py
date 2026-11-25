"""Live mana lot features."""
COLORS=('White','Blue','Black','Red','Green','Colorless')
TAGS=('treasure','InstantSorcery','ArtifactSpell','AbilityActivation','other_restriction')
NUMBERS=tuple(f'mana.{side}.{tag}.{color.lower()}' for tag in TAGS for side in ('self','opponent') for color in COLORS)


def context(raw):
    result={}
    for tag in TAGS:
        for side,player in [('self',raw['actor']),('opponent','P1' if raw['actor']=='P0' else 'P0')]:
            known='mana_lots' in raw and raw.get('mana_lots_known',[True,True])[int(player[1])]
            values=[0]*6 if known else [None]*6
            for lot in raw.get('mana_lots',[]):
                restriction=lot.get('restriction','Unrestricted')
                matches=bool(lot.get('treasure_source')) if tag=='treasure' else (
                    restriction not in ('Unrestricted',*TAGS[1:4]) if tag=='other_restriction' else restriction==tag)
                if known and lot['player']==player and matches:
                    values=[a+b for a,b in zip(values,lot['amounts'],strict=True)]
            for color,value in zip(COLORS,values,strict=True):result[f'mana.{side}.{tag}.{color.lower()}']=value
    return result
