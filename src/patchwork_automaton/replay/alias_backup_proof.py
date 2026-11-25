"""Certify any other menu option whose logit is structurally tied to a proposed negative."""
from ..backends.rustmage import load_binding
from ..baselines.standard_decks import standard_deck
from . import causal_backup as replay
from . import payment_failure_proof as payment
from .runtime_227 import RUNTIME_REVISION, RUNTIME_SCHEMA


MAX_SIBLINGS = 3
MAX_TRACE_STEPS = 1024
MAX_SEARCH_EDGES = 64


def _indices(proof, menu, indices):
    return (len(indices) <= MAX_SIBLINGS and all(type(i) is int and 0 <= i < len(menu) for i in indices)
            and list(indices) == sorted(set(indices)) and all(menu[i] not in
                (proof['selected_action'], proof['alternative_action']) for i in indices))


def certify_aliases(game, decisions, proof, menu, alias_indices):
    """An unknown, affordable or otherwise unverified sibling withholds the entire label.

    A bounded, exhaustive native tree includes rollback and every nonconcession option.
    A sibling that enters another nested attempt is left unresolved. Shared ability IDs
    and matching visible state after one chosen continuation do not certify such aliases.
    """
    if not alias_indices:
        return []
    if not _indices(proof, menu, alias_indices) or proof['proof_kind'] not in (
            'unpayable_announcement', 'single_payment_edit'):
        return None
    revision = proof['revision']
    index = next((i for i, row in enumerate(decisions) if row['revision'] == revision), None)
    if index is None or index > MAX_TRACE_STEPS:
        return None
    actor = proof['actor']
    row = decisions[index]
    if (row['actor'] != actor or row['requested'] != proof['selected_action']
            or row['action'] != row['requested'] or row['forced']):
        return None
    binding = load_binding()
    if binding.OBSERVATION_SCHEMA != RUNTIME_SCHEMA:
        raise ValueError('Alias proof requires RustMage schema 227')
    decks = [[c.name for c in standard_deck(d,catalog=game.get('deck_catalog','hartford')).cards
              for _ in range(c.quantity)] for d in game['decks']]
    budget = {'edges': MAX_SEARCH_EDGES}
    certificates = []
    with binding.Game(decks, seed=game['seed'], starting_player=game['starting_player']) as original:
        state = None
        for step in decisions[:index]:
            state = payment._apply_trace(original, state, step)
        state = replay._view(original, state, actor)
        if (not replay._same_decision(state, row) or state['revision'] != revision or
                state['turn'] != proof['turn'] or state['decision'] != proof['decision']):
            raise ValueError('Alias verification differs from recorded behavior')
        at_priority = proof['proof_kind'] == 'unpayable_announcement'
        original_outcome = proof['original_outcome']
        parent = (proof['turn'],proof['attempt_id'],actor,original_outcome['source'],original_outcome['ability'])
        if ((at_priority and (state['decision'] != 'priority' or state.get('attempt'))) or
                (not at_priority and replay._identity(state,state.get('attempt') or {}) != parent)):
            return None
        for i in alias_indices:
            action = menu[i]
            if action not in state['actions']:
                return None
            with original.clone() as sibling:
                try:
                    after = sibling.act(state, action)
                    if at_priority:
                        # A different announced card can have a different source or ability,
                        # but it must have opened its own attempt from the same priority menu.
                        owner = after.get('attempt') or after.get('last_attempt_outcome') or {}
                        identity = replay._identity(after, owner)
                        if identity[:3] != (state['turn'],revision+1,actor) or not identity[3]:
                            return None
                    else:
                        identity = parent
                    tree = payment._unpayable(sibling, after, identity, budget)
                except (binding.EngineError, payment._Inconclusive):
                    return None
                certificates.append(dict(index=i, action=action, actor=actor, turn=proof['turn'],
                    selection_revision=revision, schema=RUNTIME_SCHEMA, runtime_revision=RUNTIME_REVISION,
                    attempt_id=identity[1], source=identity[3], ability=identity[4], tree=tree))
    validate_aliases(proof, menu, alias_indices, certificates)
    return certificates


def validate_aliases(proof, menu, alias_indices, certificates):
    """The caller recomputes alias_indices from immutable packed actor inputs at load time."""
    if not isinstance(certificates,list):
        raise ValueError('Missing actor-alias certificates')
    if not alias_indices and not certificates:
        return
    if (not alias_indices or not _indices(proof, menu, alias_indices)
            or proof['proof_kind'] not in ('unpayable_announcement','single_payment_edit')
            or [c['index'] for c in certificates] != list(alias_indices)):
        raise ValueError('Every indistinguishable sibling requires its own native certificate')
    edges = [0]
    for i,c in zip(alias_indices,certificates,strict=True):
        if (c['runtime_revision'] != RUNTIME_REVISION or c['schema'] != RUNTIME_SCHEMA
                or c['action'] != menu[i] or c['actor'] != proof['actor'] or c['turn'] != proof['turn']
                or c['selection_revision'] != proof['revision'] or c['attempt_id'] != proof['attempt_id']
                or not c['source']):
            raise ValueError('Native actor-alias certificate belongs to another choice or attempt')
        if proof['proof_kind'] == 'single_payment_edit' and any(
                c[k] != proof['original_outcome'][k] for k in ('source','ability')):
            raise ValueError('Payment sibling certificate changed the objective')
        identity = (c['turn'],c['attempt_id'],c['actor'],c['source'],c['ability'])
        payment._validate_tree(c['tree'],identity,edges)
    if edges[0] > MAX_SEARCH_EDGES:
        raise ValueError('Native actor-alias certificate exceeds the search budget')
