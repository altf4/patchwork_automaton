"""Build the card-role registry from a frozen RustMage git object, without checking it out."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess


DEFAULT_REVISION = '91a7111f4d2557fb9a7f92c8d194b979c158ba67'
OUTPUT = Path(__file__).resolve().parents[1] / 'src/patchwork_automaton/data/tactical-standard-cards.json.gz'
COMBAT_KEYWORDS = {
    'deathtouch', 'defender', 'double strike', 'first strike', 'flying', 'haste', 'indestructible',
    'lifelink', 'menace', 'reach', 'trample', 'vigilance', 'fear', 'intimidate',
}
INERT_KEYWORDS = {'flash', 'hexproof', 'prowess'}
# These instructions resolve during setup. None creates a future permission,
# continuous ability, replacement effect, or delayed trigger. Whether each
# resulting board is inside the combat solver's domain is checked at admission.
ENTRY_EFFECTS = set("""
    AddMana ChooseObjects Connive Damage DamagePlayers DamageScaled Destroy Discard DiscardAnyDraw
    DistributeCounters Draw DrawScaled Exile ExileGraveyard FightSource GainLife GainLifeScaled
    Grow GrowCreatures GrowCreaturesScaled GrowScaled If IfAmountAtLeast IfManaSpent IfSubject
    LoseLife May MayDraw MayMill MayPayCosts MayPayMana Mill PutCounters PutCreatureCounters
    PutHandLand Reflexive ReturnToBattlefield ReturnToBattlefieldWithCounter ReturnToHand
    ReturnToHandOrSkip Scry Search SearchRequired SelectGroup SelectLibrary SelectLibraryTo
    SelectMilled Skip Surveil Tap TargetPlayerExilesHandCard TopLibrary Untap UpToTargets
    GrantKeywords GrantCreatures CreateTokens
""".split())
INERT_TRIGGERS = {'SpellCast', 'SelfEnters', 'SelfEntersIfCast', 'Ward', 'InterveningIf', 'Reflexive',
                  'ManaSpent', 'DuringOpponentsTurn', 'OncePerTurn'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()


def git(repo, *args, stdin=None):
    return subprocess.check_output(['git', '-C', str(repo), *args], input=stdin)


def definitions(repo, revision, cards):
    paths = [f"{revision}:src/card_definitions/{c['path']}" for c in cards]
    records = io.BytesIO(git(repo, 'cat-file', '--batch', stdin=('\n'.join(paths) + '\n').encode()))
    for card in cards:
        header = records.readline().split()
        if len(header) != 3 or header[1] != b'blob':
            raise ValueError(f"Missing native definition for {card['name']}")
        text = records.read(int(header[2])).decode()
        if records.read(1) != b'\n':
            raise ValueError('Truncated git blob')
        yield text


def stat(value):
    return int(value) if re.fullmatch(r'-?\d+', str(value)) else None


def face(card):
    return {**{k: card.get(k, '') for k in ('name', 'type_line', 'mana_cost', 'oracle_text')},
            **{k: stat(card.get(k)) for k in ('power', 'toughness')}}


def printed_lines(text, name):
    while re.search(r'\([^()]*\)', text):
        text = re.sub(r'\([^()]*\)', '', text)
    for raw in text.lower().splitlines():
        line = raw.strip().replace(name.lower(), '~').replace('this creature', '~')
        # Ability words are flavor labels preceding the actual rules sentence.
        line = re.sub(r'^[\w -]+ — (?=when |whenever )', '', line)
        if line:
            yield line


def combat_traits(native, face):
    lines = list(printed_lines(face['oracle_text'], face['name']))
    field = re.search(r'^    keywords:\s*([^,]+),', native, re.MULTILINE)
    # Only the CardRules.keywords field describes native intrinsic abilities.
    # Dynamic grants and the Oracle list can contain keywords of OTHER objects.
    flags = {f.lower().replace('_', ' ') for f in re.findall(r'Keywords::([A-Z_]+)', field[1] if field else '')}
    intrinsic = set()
    mechanics = set()
    for line in lines:
        words = {part.strip() for part in line.split(',')}
        if words <= COMBAT_KEYWORDS | INERT_KEYWORDS:
            intrinsic.update(words & COMBAT_KEYWORDS)
        elif re.fullmatch(r'ward (?:\{[^}]+\})+|(?:basic land|plains|island|swamp|mountain|forest)?cycling (?:\{[^}]+\})+', line):
            mechanics.add('cost or hand')
        elif line == '~ enters tapped.':
            mechanics.add('entry')
        elif line.startswith('when ~ enters, '):
            mechanics.add('entry')
        elif line.startswith('whenever you cast '):
            mechanics.add('cast')
        elif re.fullmatch(r'when ~ dies, (?:you gain \d+ life|each opponent loses \d+ life)\.', line):
            mechanics.add('dies')
        else:
            mechanics.add('other')

    keywords = sorted(intrinsic & flags)
    typed = re.search(r'^    effect: Effect::Creature\(\s*(-?\d+),\s*(-?\d+)\s*\)', native, re.MULTILINE)
    stats = (face['power'], face['toughness'])
    if 'other' in mechanics or not typed or tuple(map(int, typed.groups())) != stats or intrinsic != set(keywords):
        return keywords, ''
    if re.search(r'ActivationOrigin::(?!Hand\b)\w+', native):
        return keywords, ''
    triggers = set(re.findall(r'TriggerCondition::(\w+)', native))
    effects = set(re.findall(r'Instruction::(\w+)', native))
    allowed_triggers = INERT_TRIGGERS | ({'SelfDies'} if 'dies' in mechanics else set())
    if triggers - allowed_triggers:
        return keywords, ''
    if 'entry' in mechanics and effects - (ENTRY_EFFECTS | {'CounterUnlessPay'}):
        return keywords, ''
    # A resolved entry effect must not attach arbitrary instructions to this
    # board. Temporary keyword grants expire before the generated boundary.
    if 'entry' in mechanics and any(word in face['oracle_text'].lower()
                                    for word in ('for as long as', 'for the rest of', 'at the beginning of',
                                                 'gains “', 'gain “', 'has “', 'have “', 'with “')):
        return keywords, ''
    if 'dies' in mechanics:
        return keywords, 'fixed death trigger'
    if 'entry' in mechanics:
        return keywords, 'resolved entry'
    if mechanics:
        return keywords, 'casting or hand ability'
    return keywords, 'intrinsic'


def build(repo, revision):
    revision = git(repo, 'rev-parse', '--verify', f'{revision}^{{commit}}').decode().strip()
    def source(path):
        return git(repo, 'show', f'{revision}:{path}')
    oracle_bytes = source('data/standard/cards.json')
    oracle = json.loads(oracle_bytes)
    native_bytes = source('data/catalogue-identities.json')
    native = json.loads(native_bytes)
    target_bytes = source(f"data/targets/standard-{oracle['as_of']}.json")
    banned = set(json.loads(target_bytes)['banned_card_names'])
    legal = {c['oracle_id']: c for c in oracle['cards']}
    physical = sorted((c for c in native['cards'] if c['category'] == 'physical' and c['standard_legal']),
                      key=lambda c: c['name'])
    if len({c['name'] for c in physical}) != len(physical):
        raise ValueError('Duplicate legal native name')
    rows = []
    counts = Counter()
    for card, rust in zip(physical, definitions(repo, revision, physical), strict=True):
        facts = legal[card['oracle_id']]
        if card['name'] in banned or facts['name'] in banned:
            raise ValueError(f"Catalogue admits banned card {card['name']}")
        faces = [face(c) for c in facts.get('card_faces', [facts])]
        front = faces[0]
        keywords, profile = [], ''
        if (facts['layout'] == 'normal' and 'Creature' in front['type_line'].split(' — ')[0].split()
                and re.fullmatch(r'(?:\{(?:\d+|[WUBRG])\})+', front['mana_cost'])
                and front['power'] is not None and front['toughness'] is not None):
            keywords, profile = combat_traits(rust, front)
            counts['fixed_stat_creatures'] += 1
            counts['closed_combat_creatures'] += bool(profile)
        rows.append(dict(name=card['name'], oracle_id=card['oracle_id'], layout=facts['layout'],
                         mana_value=int(facts['cmc']), front=front, other_faces=faces[1:],
                         keywords=sorted(k.lower() for k in facts.get('keywords', [])),
                         combat_keywords=keywords, combat_profile=profile))
    info = dict(format='tabletop Standard', as_of=oracle['as_of'], revision=revision, source=oracle['source'],
                catalogue_sha256=digest(native_bytes), oracle_sha256=digest(oracle_bytes),
                format_target_sha256=digest(target_bytes), pool_sha256=digest(canonical(rows)),
                standard_cards=len(rows), **counts)
    return {'provenance': info, 'cards': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rustmage', type=Path, help='RustMage Git checkout containing the pinned commit')
    parser.add_argument('--revision', default=DEFAULT_REVISION)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = build(args.rustmage, args.revision)
    # A fixed timestamp and empty original filename make the gzip reproducible.
    with args.output.open('wb') as disk, gzip.GzipFile(filename='', fileobj=disk, mode='wb', mtime=0) as stream:
        stream.write(canonical(data) + b'\n')
    print(json.dumps(data['provenance'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
