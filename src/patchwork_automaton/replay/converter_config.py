"""Static feature dictionaries for live RustMage observations."""
from patchwork_automaton.neural import card_traits, compact_standard, rustmage_features, standard_features
from patchwork_automaton.replay import action_semantics, choice_semantics
from patchwork_automaton.replay import hartford_native_features as native


def configuration(cards, *, live=False):
    encoder = native.NativeEncoder(cards)
    # Live actions have already passed the shared Python semantic normalizer.
    contract = dict(representation=native.VERSION, cards=list(cards)) if live else encoder.manifest()
    config = dict(schema=1, encoder=contract,
        base_spec=compact_standard.SPEC, base_role=compact_standard.ROLE,
        base_local=compact_standard.LOCAL, role=native.ROLE, local=native.LOCAL,
        aliases=dict(card_traits.ALIASES), traits={k:list(v) for k,v in card_traits.TRAITS.items()},
        mana_values={k:v['mana_value'] for k,v in card_traits.FACTS.items()},
        unknown_traits=card_traits.UNKNOWN_TRAITS,
        actions=list(standard_features.FIELDS.items()),
        zones=rustmage_features.ZONES, steps=rustmage_features.STEPS,
        decisions=standard_features.STANDARD_DECISIONS, decision_aliases=standard_features.StandardEncoder.decision_aliases,
        base_counters=rustmage_features.COUNTERS, flags=rustmage_features.FLAGS,
        player_stats=rustmage_features.PLAYER_STATS, basics=standard_features.BASICS,
        named_counters=standard_features.NAMED_COUNTERS,
        standard_player_stats=standard_features.STANDARD_PLAYER_STATS,
        number_fields=standard_features.NUMBER_FIELDS, bool_fields=standard_features.BOOL_FIELDS,
        faces=standard_features.FACES, destinations=standard_features.DESTINATIONS,
        permanent_types=standard_features.PERMANENT_TYPES,
        categories=list(standard_features.CATEGORIES.items()),
        node_flags=native.NODE_FLAGS, node_counters=native.NODE_COUNTERS,
        context_flags=native.CONTEXT_FLAGS, context_numbers=native.CONTEXT_NUMBERS,
        local_flags=native.LOCAL_FLAGS, local_numbers=native.LOCAL_NUMBERS,
        local_scalar_extra=native.LOCAL_SCALAR_EXTRA)
    return config
