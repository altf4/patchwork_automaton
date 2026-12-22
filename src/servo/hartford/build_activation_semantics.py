"""Build a conservative semantic registry from pinned typed Rust and Oracle facts.

Simple mana/draw abilities are matched by their complete supported cost, guard,
target and effect contracts. Complex rows below are individually reviewed; their
typed source and exact slot blocks are retained as reproducible evidence.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re

from ._arena_metadata import metadata_fingerprint
from .action_semantics import normalize_ability_text, semantic_key
from .card_vocabulary import metadata

REVISION = '0ddbc78533db881eee69004ee319aa409a84c2df'


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def split_top(value):
    parts, start, depth, quoted, escape = [], 0, 0, False, False
    for i, ch in enumerate(value):
        if quoted:
            if escape: escape = False
            elif ch == '\\': escape = True
            elif ch == '"': quoted = False
            continue
        if ch == '"': quoted = True
        elif ch in '([{': depth += 1
        elif ch in ')]}': depth -= 1
        elif ch == ',' and depth == 0:
            parts.append(value[start:i].strip()); start = i + 1
    parts.append(value[start:].strip())
    return [part for part in parts if part]


def bracket(value, start):
    opening = value[start]; closing = {'[':']','{':'}','(':')'}[opening]
    depth, quoted, escape = 0, False, False
    for i in range(start, len(value)):
        ch = value[i]
        if quoted:
            if escape: escape = False
            elif ch == '\\': escape = True
            elif ch == '"': quoted = False
            continue
        if ch == '"': quoted = True
        elif ch == opening: depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0: return value[start+1:i], i+1
    raise ValueError('Unclosed source expression')


def activations(text):
    match = re.search(r'\bactivated\s*:\s*&\[', text)
    if not match: return []
    inner, _ = bracket(text, match.end()-1)
    return split_top(inner)


def fields(text):
    if '{' not in text: return {}
    body, _ = bracket(text, text.index('{'))
    return {p.split(':',1)[0].strip():p.split(':',1)[1].strip()
            for p in split_top(body) if ':' in p and not p.startswith('..')}


def compact(text):
    return re.sub(r'\s+', '', text)


def array(text):
    text = compact(text)
    if text == '[0;6]': return [0]*6
    if not re.fullmatch(r'\[(?:\d+,?)+\]', text): return None
    out = [int(v) for v in text.strip('[]').split(',') if v]
    return out if len(out) == 6 else None


def mana_text(values):
    return ''.join('{' + color + '}' for color, count in zip('WUBRGC', values) for _ in range(count))


def cost_text(expr):
    if not expr.startswith('ActivationCost {'): return None
    cost = fields(expr)
    if '..ActivationCost::ZERO' in expr:
        defaults = dict(colored='[0;6]',generic='0',alternatives='&[]',additional='None',
            mana_component='false',tap='false',sacrifice='false',exile_self='false',
            discard='false',life='0',remove='None',loyalty='None')
        defaults.update(cost);cost=defaults
    if set(cost) != {'colored','generic','alternatives','additional','mana_component','tap',
                     'sacrifice','exile_self','discard','life','remove','loyalty'}: return None
    if any(compact(cost[k]) != v for k,v in [('alternatives','&[]'),('additional','None'),
                                           ('remove','None'),('loyalty','None')]): return None
    colors = array(cost['colored'])
    if colors is None or not cost['generic'].isdigit() or not cost['life'].isdigit(): return None
    if any(cost[k] not in ('true','false') for k in ('mana_component','tap','sacrifice','exile_self','discard')): return None
    generic = int(cost['generic'])
    mana = ('{' + str(generic) + '}' if generic else '') + mana_text(colors)
    if cost['mana_component'] == 'true' and not mana: mana = '{0}'
    parts = [mana] if mana else []
    if cost['tap'] == 'true': parts.append('{T}')
    if cost['life'] != '0': parts.append('Pay ' + cost['life'] + ' life')
    if cost['sacrifice'] == 'true': parts.append('Sacrifice ~')
    if cost['exile_self'] == 'true': parts.append('Exile ~')
    if cost['discard'] == 'true': parts.append('Discard ~')
    return ', '.join(parts)


def simple_contract(block):
    if not block.startswith('ActivatedAbility {'): return []
    row = fields(block); cost = cost_text(row.get('cost',''))
    if set(row) != {'exhaust','guard','cycling','origin','cost','targets','program','sorcery','once_per_turn'}: return []
    if cost is None or row.get('exhaust') != 'false' or row.get('once_per_turn') != 'false': return []
    if compact(row.get('targets','')) not in ('TargetPlan::NONE','TargetPlan::Single(TargetSpec::NONE)'): return []
    program, guard = compact(row.get('program','')), row.get('guard','')
    if row.get('cycling') == 'true' and row.get('origin') == 'ActivationOrigin::Hand':
        if program == '&[Instruction::Draw(PlayerSet::Controller,1)]' and guard == 'ActivationGuard::Always' and row.get('sorcery') == 'false':
            mana = cost.removesuffix(', Discard ~')
            if mana != cost and re.fullmatch(r'(?:\{[0-9WUBRGC]+\})+',mana):
                return [('Cycling '+mana, 'cycling', [])]
        return []
    if row.get('origin') != 'ActivationOrigin::Battlefield' or row.get('cycling') != 'false' or row.get('sorcery') != 'false': return []
    suffixes = ['']
    if guard != 'ActivationGuard::Always':
        match = re.fullmatch(r'ActivationGuard::ControlSubtypeAny\(&\[(.*?)\]\)', compact(guard))
        if not match: return []
        types = re.findall(r'"([A-Za-z]+)"',match.group(1))
        if len(types) != 2: return []
        article=lambda name: ('an ' if name[0].lower() in 'aeiou' else 'a ')+name
        suffixes = [' Activate only if you control '+article(a)+' or '+article(b)+'.' for a,b in itertools.permutations(types)]
    fixed = re.fullmatch(r'&\[Instruction::AddMana\(ManaProduction::Fixed\((\[.*\])\)\)\]',program)
    choice = re.fullmatch(r'&\[Instruction::AddMana\(ManaProduction::Choice\{mask:(\d+),amount:1,?\}\)\]',program)
    anycolor = program == '&[Instruction::AddMana(ManaProduction::AnyColor)]'
    if fixed:
        amounts = array(fixed.group(1))
        if amounts is None: return []
        bodies = [('Add '+mana_text(amounts)+'.',[])]
    elif choice:
        colors = [c for i,c in enumerate('WUBRGC') if int(choice.group(1)) & (1<<i)]
        if colors==list('WUBRG'):
            bodies=[('Add one mana of any color.',[])]
        elif len(colors)==2:
            bodies = [('Add {'+a+'} or {'+b+'}.',['Add {'+a+'}.','Add {'+b+'}.']) for a,b in itertools.permutations(colors)]
        else:return []
    elif anycolor:
        bodies = [('Add one mana of any color.', [])]
    elif guard == 'ActivationGuard::Always' and program == '&[Instruction::Draw(PlayerSet::Controller,1)]':
        bodies = [('Draw a card.', [])]
    elif guard == 'ActivationGuard::Always' and (gain := re.fullmatch(r'&\[Instruction::GainLife\(PlayerSet::Controller,(\d+)\)\]',program)):
        bodies = [('You gain '+gain.group(1)+' life.', [])]
    else: return []
    return [(cost+': '+body+suffix,'complete_simple_typed_contract',
             [cost+': '+alias+suffix for alias in aliases]) for body,aliases in bodies for suffix in suffixes]


# Each entry is an explicitly reviewed cost/effect/target correspondence; the
# actual pinned block is emitted in the artifact, so the assignment is auditable.
REVIEWED = {
    'Fabled Passage': [(0,'{T}, Sacrifice', ['Instruction::CaptureSearchResult','SearchFilter::BasicLand','maximum: 1','tapped: true','UntapSearchResultIfLandsAtLeast(4)'])],
    'Escape Tunnel': [
        (0,'{T}, Sacrifice', ['SearchFilter::BasicLand','maximum: 1','tapped: true']),
        (1,'{T}, Sacrifice', ['TargetPredicate::PowerAtMost(2)','Keywords::CANT_BE_BLOCKED'])],
    'Soulstone Sanctuary': [(1,'{4}:',['generic: 4','AnimationCreatureTypes::All','base: Some((3, 3))','Keywords::VIGILANCE','AnimationDuration::Permanent'])],
    'Ghost Vacuum': [
        (0,'{T}:',['tap: true','TargetZone::Graveyard','Instruction::ExileGraveTargetsLinked']),
        (1,'{6},',['generic: 6','tap: true','sacrifice: true','Instruction::ReturnLinkedGhosts','sorcery: true'])],
    'Keen-Eyed Curator': [(0,'{1}:',['generic: 1','TargetZone::Graveyard','Instruction::ExileGraveTargetsLinked'])],
    'Floodpits Drowner': [(0,'{1}{U},',['generic: 1','colored: [0, 1, 0, 0, 0, 0]','tap: true','HasCounter(CounterKind::Stun)','Instruction::ShuffleSourceAndTargetIntoLibraries'])],
    'Fomori Vault': [(1,'{3},',['generic: 3','EffectChoiceKind::Discard','tap: true','LibrarySelectionCount::Fixed(1)','LibraryRemainder::BottomRandom','kind: 16','LibraryPickDestination::Hand'])],
    'Kaito, Bane of Nightmares': [
        (0,'+1:', ['cost: loyalty(1)','Instruction::CreateEmblem(Card(5476))']),
        (2,'0:', ['cost: loyalty(0)','Instruction::Surveil(2)','StepGuard::OpponentLostLife','Instruction::Draw(PlayerSet::Controller, 1)']),
        (3,'−2:', ['cost: loyalty(-2)','one(TargetRule::Creature)','Instruction::Tap','CounterKind::Stun','amount: 2'])],
    'Restless Reef': [(2,'{2}{U}{B}:',['colored: [0, 1, 1, 0, 0, 0]','generic: 2','Shark','base: Some((4, 4))','Keywords::DEATHTOUCH','AnimationDuration::EndOfTurn'])],
    'Restless Cottage': [(1,'{2}{B}{G}:',['colored: [0, 0, 1, 0, 1, 0]','generic: 2','Horror','base: Some((4, 4))','AnimationDuration::EndOfTurn'])],
    'Restless Anchorage': [(1,'{1}{W}{U}:',['colored: [1, 1, 0, 0, 0, 0]','generic: 1','Bird','base: Some((2, 3))','Keywords::FLYING','AnimationDuration::EndOfTurn'])],
    'Great Hall of the Biblioplex': [
        (1,'{T}, Pay',['tap: true','life: 1','mask: 31','ManaRestriction::InstantSorcery']),
        (2,'{5}:',['generic: 5','AnimateSourceIfNoncreature','Named(&["Wizard"])','base: Some((2, 4))','AnimationDuration::Permanent','ability: 0'])],
    'Ba Sing Se': [(1,'{2}{G},',['generic: 2','colored: [0, 0, 0, 0, 1, 0]','tap: true','kinds: 2','relation: 0','Instruction::AnimateEarthbendTargets','CounterKind::PlusOne','amount: 2','Instruction::RegisterEarthbendReturn','sorcery: true'])],
    'Case of the Uneaten Feast': [(0,'Solved —',['ActivationGuard::SourceSolved','sacrifice: true','Instruction::GrantCreatureGraveyardCast'])],
    'Fountainport': [
        (1,'{2},',['generic: 2','tap: true','EffectChoiceKind::Sacrifice','tokens: Some(true)','Instruction::Draw(PlayerSet::Controller, 1)']),
        (2,'{3},',['generic: 3','tap: true','life: 1','token: Card(5317)','amount: 1','tapped: false']),
        (3,'{4},',['generic: 4','tap: true','token: Card(5302)','amount: 1','tapped: false'])],
    'Abandoned Air Temple': [(1,'{3}{W},',['generic: 3','colored: [1, 0, 0, 0, 0, 0]','tap: true','Instruction::PutCreatureCounters','relation: 0','CounterKind::PlusOne','amount: 1'])],
    'The Ooze': [(0,'{T}:',['tap: true','TargetZone::Graveyard','Instruction::Exile','token: Card(5278)','amount: 1'])],
    'Mistrise Village': [(1,'{U},',['colored: [0, 1, 0, 0, 0, 0]','tap: true','Instruction::GrantNextSpellUncounterable'])],
    'Firdoch Core': [(1,'{4}:',['generic: 4','artifact: true','base: Some((4, 4))','AnimationDuration::EndOfTurn'])],
    "Aang's Iceberg": [(0,'Waterbend {3}:',['generic: 3','Instruction::WaterbendCost(3)','Instruction::SacrificeSourceOrSkip','Instruction::Scry(2)'])],
    'Formidable Speaker': [(0,'{1},',['generic: 1','tap: true','kinds: 0','other: true','Instruction::Untap'])],
    'Pinnacle Starcage': [(0,'{6}{W}{W}:',['generic: 6','colored: [2, 0, 0, 0, 0, 0]','LinkedExileToGraveyardTokens { token: Card(5309) }','Instruction::SacrificeSource'])],
    'Demolition Field': [(1,'{2},',['generic: 2','tap: true','sacrifice: true','relation: 1','TargetPredicate::Nonbasic','Instruction::DestroyLandAndSearch'])],
    'Repurposing Bay': [(0,'{2},',['generic: 2','tap: true','EffectChoiceKind::Sacrifice','kinds: 16','other: true','SearchSacrificedManaValue','increment: 1','sorcery: true'])],
}

# Independently reviewed token definitions, whose catalogue identities are not
# ordinary Oracle card names. Arena display aliases are scoped to these rows.
TOKEN_GROUPS = {'Food':197,'Clue':152,'Treasure':183,'Lander':369,'Map':304,'Mutagen':392}
TOKEN_REVIEW = {
    'Lander':['generic: 2','tap: true','sacrifice: true','SearchFilter::BasicLand','maximum: 1','tapped: true'],
    'Map':['generic: 1','tap: true','sacrifice: true','kinds: 1','relation: 0','Instruction::Explore(Subject::Targets)','sorcery: true'],
    'Mutagen':['generic: 1','tap: true','sacrifice: true','one(TargetRule::Creature)','CounterKind::PlusOne','amount: 1','sorcery: true'],
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args(); engine=args.engine
    source = json.loads((engine/'data/standard/cards.json').read_text())
    facts={c['name']:c for c in source['cards']}
    for c in list(facts.values()):
        for face in c.get('card_faces',[]): facts.setdefault(face['name'],face)
    supplemental=json.loads((engine/'data/supplemental/card-oracle-facts.json').read_text())
    for c in supplemental['cards']: facts.setdefault(c['facts']['name'],c['facts'])
    catalogue=json.loads((engine/'data/catalogue-identities.json').read_text())
    identities=catalogue['cards']
    token_aliases={t['factory_identity']:t['name'].removesuffix(' Token')
                   for t in catalogue['tokens'] if t['name'].removesuffix(' Token') in TOKEN_GROUPS}
    groups=defaultdict(list)
    for group,text in metadata()['abilities'].items():groups[normalize_ability_text(text)].append(int(group))
    rows=[];seen=set();coverage=Counter()
    for card in identities:
        name=card['name'];oracle=facts.get(name,{})
        token=token_aliases.get(name)
        if token: oracle=dict(oracle_text=metadata()['abilities'][str(TOKEN_GROUPS[token])])
        path=engine/'src/card_definitions'/card['path'];text=path.read_text();blocks=activations(text)
        if not blocks:continue
        coverage['typed_slots']+=len(blocks)
        lines=oracle.get('oracle_text','').splitlines()
        normalized={normalize_ability_text(line,name):line for line in lines}
        candidates={}
        legacy=re.search(r'legacy_subtype_mana_activation\s*:\s*Some\((\d+)\)',text)
        legacy_slot=int(legacy.group(1)) if legacy else None
        if token in TOKEN_REVIEW:
            if len(blocks)!=1 or not all(fragment in blocks[0] for fragment in TOKEN_REVIEW[token]):
                raise ValueError(('Reviewed token definition changed',name))
            candidates[0]=(lines[0],'individually_reviewed_token_cost_effect_targets',[],lines[0])
        for slot,block in enumerate(blocks):
            for full,method,aliases in simple_contract(block):
                norm=normalize_ability_text(full,name)
                matches=[(k,v) for k,v in normalized.items() if k==norm or
                         (method=='cycling' and k.startswith(norm+' ('))]
                if matches:candidates[slot]=(full,method,aliases,matches[0][1])
        used=Counter()
        for slot,prefix,fragments in REVIEWED.get(name,[]):
            matches=[line for line in lines if line.startswith(prefix)]
            number=used[prefix];used[prefix]+=1
            if number>=len(matches):raise ValueError(('Missing reviewed Oracle line',name,prefix))
            line=matches[number]
            block=blocks[slot]
            if not all(fragment in block for fragment in fragments):raise ValueError(('Reviewed source changed',name,slot))
            aliases=[]
            # Arena loyalty group text omits its separately prompted counter cost.
            if name=='Kaito, Bane of Nightmares':aliases.append(line.split(':',1)[1].strip())
            if name in ('Ba Sing Se',"Aang's Iceberg"):
                # Only these explicitly inspected reminder paragraphs are absent
                # from Arena's pinned activation text. Other parentheses remain.
                aliases.append(line.split(' (',1)[0])
            candidates[slot]=(line,'individually_reviewed_typed_cost_effect_targets',aliases,line)
        for slot,(full,method,aliases,line) in candidates.items():
            if slot==legacy_slot:continue
            if (name,slot) in seen:continue
            seen.add((name,slot));block=blocks[slot]
            texts=[full,*aliases]
            matched=sorted({g for t in texts for g in groups.get(normalize_ability_text(t,name),[])})
            # A semantic row remains useful live even when Arena has no such card.
            rows.append(dict(card=name,slot=slot,key=semantic_key(full,name),text=full,
                arena_groups=matched,arena_aliases=aliases,
                arena_card_aliases=[token] if token else [],
                action_kinds=['AnnounceMana','ActivateMana'] if 'Instruction::AddMana' in block else ['AnnounceActivate','Activate'],
                verification=method,oracle_line=line,typed_definition_path='src/card_definitions/'+card['path'],
                typed_definition_sha256=sha(text),typed_slot_sha256=sha(block),typed_slot_source=block))
            program=compact(fields(block).get('program',''))
            fixed=re.fullmatch(r'&\[Instruction::AddMana\(ManaProduction::Fixed\((\[.*\])\)\)\]',program)
            rows[-1]['fixed_production']=array(fixed.group(1)) if fixed else None
            coverage[method]+=1
            coverage['slots_with_arena_groups']+=bool(matched)
    intrinsic={c['name']:dict(kind=c['kind'],mana_color=c['mana_color'],
        basic_types=[t for t in ('Plains','Island','Swamp','Mountain','Forest') if t in c['type_line'].split(' — ')[-1].split()])
        for c in identities if c.get('kind',0)&2 or c.get('mana_color') is not None}
    payload=dict(schema=1,runtime_revision=REVISION,arena_metadata_sha256=metadata()['sha256'],intrinsic_sources=intrinsic,
        source_hashes={p:sha((engine/p).read_bytes()) for p in ['data/standard/cards.json','data/supplemental/card-oracle-facts.json',
            'data/catalogue-identities.json','crates/engine/src/engine_activations.rs','crates/engine/src/cards.rs',
            'crates/engine/src/engine_ability_world.rs','crates/engine/src/engine_subtypes.rs','crates/engine/src/card_activation_slots.rs']},
        contract='Printed direct activation slots; verified typed cost/guard/effect/target contracts. Unknown and granted activations remain explicit.',
        counts=dict(coverage),abilities=sorted(rows,key=lambda r:(r['card'],r['slot'])))
    if args.output.suffix == '.gz':
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        output = gzip.compress(raw, mtime=0)
    else:
        output = (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode()
    args.output.write_bytes(output)
    print(json.dumps(dict(counts=payload['counts'], bytes=len(output), sha256=sha(output),
                          metadata_sha256=metadata_fingerprint(payload))))


if __name__=='__main__':main()
