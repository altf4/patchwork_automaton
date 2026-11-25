"""Static feature dictionaries shared by Rust replay and live encoders."""
from patchwork_automaton.neural import card_traits, compact_standard, rustmage_features, standard_features
from patchwork_automaton.replay import action_semantics, arena_state, choice_semantics
from patchwork_automaton.replay import hartford_native_features as native


def configuration(cards, *, live=False):
    encoder = native.NativeEncoder(cards)
    # Live actions have already passed the shared Python semantic normalizer.
    # Export only numerical dictionaries; large Arena lookup trees are needed
    # solely by the standalone replay converter.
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
    if live:
        return config
    from .staged_replay import pure_tap, mana_recipe, mana_readiness, static_mana_options, terminal_sacrifice_ability, VERSION as expansion_version
    state = arena_state.metadata()
    config["staged_expansion"] = expansion_version
    config["pure_tap_groups"] = sorted({g for g in (1001,1002,1003,1004,1005,1152, *map(int,state["abilities"])) if pure_tap(g)})
    groups=sorted({1001,1002,1003,1004,1005,1152,*map(int,state["abilities"])})
    config["mana_readiness"]={str(g):mana_readiness(g) for g in groups if mana_readiness(g) is not None}
    config["mana_recipes"]={str(g):mana_recipe(g) for g in groups if mana_recipe(g) is not None}
    config["static_mana_options"]={str(g):options for g in groups if (options:=static_mana_options(g)) is not None}
    config['terminal_sacrifice_groups']=[g for g in groups if terminal_sacrifice_ability(g)]
    from .staged_attempt_inputs import tap_cost
    config['root_tap_cost_groups']=[g for g in groups if tap_cost(g)]
    from .staged_declarations import metadata as declaration_metadata
    config['spell_cost_templates']=declaration_metadata()
    from .staged_embedded import metadata as announcement_metadata
    config['announcement_templates']=announcement_metadata()
    config['binary_cast_options'] = {
        group: phase for group, text in state['abilities'].items()
        for phase in ('kicker', 'offspring')
        if action_semantics.normalize_ability_text(text).startswith(phase+' ')
    }
    modes = {}
    for group, text in state['abilities'].items():
        canonical, cost, has_cost = choice_semantics._mode_text(text)
        modes[group] = dict(text=canonical, displayed_mana=cost, has_cost=has_cost)
    runtime, arena = action_semantics._indices()
    config.update(counter_types=state['counter_types'], keyword_groups=arena_state.keyword_groups(),
        ability_keys={g:action_semantics.semantic_key(t) for g,t in state['abilities'].items()},
        runtime_abilities=[[name,slot,kind,key] for (name,slot,kind),key in sorted(runtime.items())],
        intrinsic_sources=action_semantics.ability_metadata()["intrinsic_sources"],
        runtime_fields=__import__("patchwork_automaton.replay.runtime_213",fromlist=["NEW_FIELDS"]).NEW_FIELDS,
        runtime_decisions=__import__("patchwork_automaton.replay.runtime_213",fromlist=["NEW_DECISIONS"]).NEW_DECISIONS,
        verified_abilities=[[name,group,kind,key] for (name,group,kind),key in sorted(arena.items())],
        fixed_productions=action_semantics._fixed_productions(), modes=modes,
        intrinsic=[action_semantics._intrinsic_result(i) for i in range(6)])
    return config

