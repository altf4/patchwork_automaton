"""Mana provenance shared by source reconstruction and runtime encoding."""
COLORS=('White','Blue','Black','Red','Green','Colorless')
TAGS=('treasure','InstantSorcery','ArtifactSpell','AbilityActivation','other_restriction')
NUMBERS=tuple(f'mana.{side}.{tag}.{color.lower()}' for tag in TAGS for side in ('self','opponent') for color in COLORS)


def from_arena(players):
    lots=[]
    for player in players:
        seat=player.get('systemSeatNumber')
        if seat not in (1,2):continue
        for unit in player.get('manaPool',[]):
            color=unit.get('color','').removeprefix('ManaColor_')
            if color not in COLORS:continue
            amounts=[0]*6;amounts[COLORS.index(color)]=unit.get('count',0)
            lots.append(dict(lot=len(lots),player='P'+str(seat-1),amounts=amounts,
                             treasure_source=any(s.get('type')=='ManaSpecType_FromTreasure' for s in unit.get('specs',[])),
                             restriction='ArenaUnknown' if any(s.get('type')=='ManaSpecType_Restricted' for s in unit.get('specs',[])) else 'Unrestricted',
                             arena_specs=unit.get('specs',[])))
    return lots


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


def produced(raw,production,treasure,restriction='Unrestricted'):
    lots=raw.setdefault('mana_lots',[])
    lots.append(dict(lot=len(lots),player=raw['actor'],amounts=list(production),treasure_source=treasure,
                     restriction=restriction,spell_bonus='None',retention='Step',copy_source=None))


def eligible(restriction,obj,ability):
    types=obj.get('cardTypes',[])
    return (restriction=='Unrestricted' or restriction=='AbilityActivation' and ability
            or restriction=='ArtifactSpell' and not ability and 'CardType_Artifact' in types
            or restriction=='InstantSorcery' and not ability and bool({'CardType_Instant','CardType_Sorcery'}&set(types)))


def available(raw,obj,ability):
    pool=list(raw['players'][int(raw['actor'][1])]['mana'])
    if any(v is None for v in pool):return [None]*6
    for lot in raw.get('mana_lots',[]):
        if lot['player']==raw['actor'] and not eligible(lot.get('restriction','Unrestricted'),obj,ability):
            pool=[a-b for a,b in zip(pool,lot['amounts'],strict=True)]
    if any(v is None or v<0 for v in pool):raise ValueError('Unknown or inconsistent mana pool')
    return pool
