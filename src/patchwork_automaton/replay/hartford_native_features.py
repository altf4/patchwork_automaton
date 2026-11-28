"""Hartford sparse features with explicit additional native choice vocabulary.

The base columns retain their existing meanings. Extra columns describe choice
domains and missing observations, never response IDs, match IDs or future data.
"""
from dataclasses import dataclass, replace
from functools import cached_property
import hashlib
import json

import numpy as np

from ..neural import compact_standard as base
from ..neural import compact_identity as identity
from ..neural import card_traits, identity_features
from ..neural.features import numeric
from ..neural.rustmage_features import STEPS, visible_identity
from ..neural.rustmage_features import ZONES
from ..neural.standard_features import expand_standard_options
from .runtime_213 import NEW_FIELDS, NEW_DECISIONS, RUNTIME_SCHEMA, project_action
from .hartford_native_context import canonical_context, SELECTION_DECISIONS, SELECTION_HINTS
from .card_vocabulary import COUNTERS, metadata, normalize_runtime_counters
from . import native_action_features as action_features
from . import runtime_227 as staged
from . import mana_provenance, decklist_features as decklists
from .decklist_features import VERSION as DECKLIST_VERSION

VERSION = 'arena-hartford-sparse-v6-staged'
NODE_FLAGS = ('zone.sideboard', 'zone.deck', 'face_down', 'token', 'ability',
              'controller_unknown', 'selected', 'unknown_identity', 'keywords_unknown', 'counters_unknown', 'properties_unknown')
NODE_COUNTERS = tuple(name for name in COUNTERS if name not in ('plus_one', 'minus_one', 'stun', 'loyalty', 'lore'))
CONTEXT_FLAGS = ('state_complete', 'state_partial', 'starting_player', 'sideboard_remove',
                 'sideboard_add', 'number_digit', 'grouping', 'generic_selection',
                 'cancel', 'undo', 'cost_choice', 'replacement_choice') + tuple('runtime.'+name for name in NEW_DECISIONS)
CONTEXT_FLAGS += ('stack_targets_unknown',)
CONTEXT_FLAGS += staged.CONTEXT_FLAGS
CONTEXT_NUMBERS = ('minimum', 'maximum', 'prefix', 'remaining_digits', 'position',
                   'selected_count', 'required_count', 'group_index', 'pool_size')
CONTEXT_NUMBERS += staged.CONTEXT_NUMBERS
CONTEXT_NUMBERS += mana_provenance.NUMBERS
LOCAL_FLAGS = ('sideboard_out', 'sideboard_in', 'digit', 'assign_group', 'select_group',
               'cancel', 'undo', 'cost_choice', 'replacement_choice', 'finish') + tuple('runtime.'+name for name in NEW_FIELDS)
LOCAL_FLAGS += ('ability_unmapped',)
LOCAL_FLAGS += action_features.FLAGS
LOCAL_FLAGS += staged.LOCAL_FLAGS
LOCAL_NUMBERS = ('ordinal', 'group_size', 'digit') + action_features.NUMBERS
NODE_EXTRA = len(NODE_FLAGS) + len(NODE_COUNTERS)
CONTEXT_EXTRA = len(CONTEXT_FLAGS) + 2 * len(CONTEXT_NUMBERS)
LOCAL_SCALAR_EXTRA = len(LOCAL_FLAGS) + 2 * len(LOCAL_NUMBERS)
LOCAL_EXTRA = LOCAL_SCALAR_EXTRA + len(action_features.KEYS)
SPEC = dict(base.SPEC, entities=base.SPEC['entities'] + NODE_EXTRA,
            context=base.SPEC['context'] + CONTEXT_EXTRA,
            candidates=base.SPEC['candidates'] + 3 * NODE_EXTRA + LOCAL_EXTRA)
ROLE = base.ROLE + NODE_EXTRA
LOCAL = base.LOCAL + LOCAL_EXTRA


def catalog(names):
    original = list(identity_features.CARDS)
    return original + sorted(set(names) - set(original) - {None, ''})


def append_columns(csr, rows, offset):
    splits, columns, values = csr
    out_columns, out_values, out_splits = [], [], [0]
    for index, additions in enumerate(rows):
        start, end = int(splits[index]), int(splits[index + 1])
        out_columns.extend(columns[start:end]); out_values.extend(values[start:end])
        for number, value in enumerate(additions):
            if value:
                out_columns.append(offset + number); out_values.append(value)
        out_splits.append(len(out_columns))
    return (np.asarray(out_splits, np.int32), np.asarray(out_columns, np.int32),
            np.asarray(out_values, np.float32))


def extra(values, flags, numbers=()):
    return ([float(bool(values.get(key))) for key in flags]
            + sum((numeric(values.get(key)) for key in numbers), []))


@dataclass
class NativeDecision(identity.IdentityDecision):
    identity_count: int = 0
    ability_group_ids: np.ndarray | None = None
    ability_unique_ids: np.ndarray | None = None
    semantic_audit: tuple = ()
    input_format = VERSION


@dataclass(kw_only=True)
class DecklistDecision(NativeDecision):
    visibility_mode: str
    deck_status: np.ndarray
    deck_splits: np.ndarray
    deck_card_ids: np.ndarray
    deck_copy_counts: np.ndarray
    input_format = DECKLIST_VERSION

    @property
    def nbytes(self):
        return super().nbytes + sum(getattr(self, name).nbytes for name in decklists.ARRAYS)


class _BaseEncoder(identity.IdentityEncoder):
    def __init__(self, cards, **kwargs):
        super().__init__(**kwargs)
        self.lookup = {name: index + 1 for index, name in enumerate(cards)}

    def identity_id(self, name):
        return self.lookup.get(card_traits.ALIASES.get(name, name), 0)

    @staticmethod
    def entity_row(obj, side, *, player=False):
        obj = dict(obj, counters=normalize_runtime_counters(obj.get('counters')))
        row=identity.IdentityEncoder.entity_row(obj,side,player=player)
        if (obj.get('_native_flags') or {}).get('controller_unknown'):
            row[len(ZONES):len(ZONES)+2]=[0.,0.]
        return row


class NativeEncoder:
    registry = identity.IdentityEncoder.registry
    card_count = 1
    feature_spec = SPEC
    actions = identity.IdentityEncoder.actions

    def __init__(self, cards, *, allow_concede=False, visibility_mode=None):
        self.visibility_mode = None if visibility_mode is None else decklists.check_mode(visibility_mode)
        self.cards = tuple(cards)
        if self.cards[:len(identity_features.CARDS)] != tuple(identity_features.CARDS):
            raise ValueError('Native vocabulary must preserve all Hartford card indices')
        self.allow_concede = allow_concede
        self.base = _BaseEncoder(self.cards, allow_concede=allow_concede)

    @cached_property
    def _deck_lookup(self):
        return decklists.deck_identities(self.cards)

    def deck_identity_id(self, name):
        return decklists.deck_identity_id(self._deck_lookup, name)

    def decklist_decision(self, record, raw):
        if self.visibility_mode is None:
            return record
        arrays = decklists.seat_arrays(raw, self.visibility_mode, self.deck_identity_id)
        return DecklistDecision(**vars(record), visibility_mode=self.visibility_mode, **arrays)

    def expand_options(self, decision):
        # No finite candidate prefix: large domains are processed by the policy
        # wrapper/adapter; finite engine choices are all retained here.
        return expand_standard_options(decision, allow_concede=self.allow_concede, limit=2**63-1)

    def manifest(self):
        from .runtime_213 import RUNTIME_REVISION
        result = dict(backend='rustmage', representation=VERSION, feature_spec=SPEC,
                      allow_concede=self.allow_concede, actions=self.base.action_fields,
                      cards=list(self.cards), base=self.base.manifest(),
                      node_flags=NODE_FLAGS, context_flags=CONTEXT_FLAGS,
                      state_metadata_sha256=metadata()['sha256'], node_counters=NODE_COUNTERS,
                      keyword_contract='Live server abilities; missingness is explicit, no printed-trait fallback',
                      ability_contract='Verified action meanings share categorical features; unresolved cases retain explicit coverage receipts',
                      action_semantics=action_features.manifest(),
                      state_contract=dict(player_counters=True, poison_field_in_named_features=True,
                                          counter_semantics='absolute snapshots',
                                          keyword_semantics='current server ability list',
                                          stack_target_completeness='explicit; legacy visibility is unknown'),
                      context_numbers=CONTEXT_NUMBERS, local_flags=LOCAL_FLAGS,
                      local_numbers=LOCAL_NUMBERS,
                      context_contract=dict(shared_selection_decisions=SELECTION_DECISIONS,
                                            omitted_selection_hints=SELECTION_HINTS,
                                            numeric_factor_context=True),
                      runtime_projection=dict(revision=RUNTIME_REVISION,schema=RUNTIME_SCHEMA,
                                              feature_schema=198,new_action_fields=NEW_FIELDS),
                      staged_runtime=dict(revision=staged.FEATURE_RUNTIME_REVISION,schema=staged.RUNTIME_SCHEMA,
                                          action_contract=staged.ACTION_CONTRACT,controls=staged.CONTROLS,
                                          stages=staged.STAGES,outcomes=staged.OUTCOMES),
                      contract='Same Hartford network topology; additional input vocabulary only')
        if self.visibility_mode is not None:
            from .tactical_standard_pool import standard_pool_provenance
            result.update(deck_faces_sha256=standard_pool_provenance()['pool_sha256'],
                          representation=DECKLIST_VERSION, visibility_mode=self.visibility_mode,
                          decklist_schema=decklists.SCHEMA, deck_status=decklists.STATUS,
                          deck_sides=('own', 'opponent'),
                          contract='Hartford with count-weighted starting-deck identity summaries')
        result['fingerprint'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        return result

    def prepare(self, obs, *, choices=None, context_extra=None, local_extra=None):
        """Shared action-meaning contract for reference and native playback."""
        choices = self.expand_options(obs.decision) if choices is None else choices
        context_extra=dict(staged.context(obs.native),**mana_provenance.context(obs.native),**(context_extra or {}))
        ability_groups = np.zeros(len(choices), np.int64)
        ability_unique = np.zeros(len(choices), np.int64)
        unmapped = []
        semantic_rows = []
        semantic_audit = []
        normalized = []
        local_extra = [dict(row) for row in local_extra] if local_extra is not None else [{} for _ in choices]
        if len(local_extra) != len(choices):
            raise ValueError('Candidate feature count differs')
        for index, (response, action) in enumerate(choices):
            local_extra[index]=dict(local_extra[index],**staged.action_context(obs.native,action))
            ability = action.get('ability')
            is_arena = isinstance(ability, dict) and ability.get('namespace') == 'arena'
            if is_arena:
                ability_groups[index] = ability.get('group_id') or 0
                ability_unique[index] = ability.get('unique_id') or 0
            action, additions, semantic, audit = action_features.normalize(obs.native, action, local_extra[index])
            if action['kind'] in staged.CONTROLS:
                action, control_flags=staged.project_action(action)
                additions.update(control_flags)
            if isinstance(action.get('ability'), dict):
                action = dict(action, ability=None)
            additions.setdefault('ability_unmapped', is_arena and action.get('ability') is None)
            unmapped.append(additions)
            semantic_rows.append(semantic)
            semantic_audit.append(audit)
            normalized.append((response, action))
        choices = tuple(normalized)
        local_extra = unmapped
        from .runtime_225 import uses_frozen_projection
        if obs.native['schema']==staged.RUNTIME_SCHEMA or uses_frozen_projection(obs.native):
            from ..backends.rustmage import OBSERVATION_SCHEMA
            normalized=[]; additions=[]
            for response,action in choices:
                projected,extra_flags=(staged.project_action(action) if obs.native['schema']==staged.RUNTIME_SCHEMA
                                       else project_action(action))
                if obs.native['schema'] == 225:
                    from .runtime_225 import project_categories
                    projected = project_categories(projected)
                normalized.append((response,projected));additions.append(extra_flags)
            if local_extra is None:local_extra=additions
            else:local_extra=[dict(a,**b) for a,b in zip(additions,local_extra,strict=True)]
            choices=tuple(normalized)
            raw=dict(obs.native, schema=OBSERVATION_SCHEMA, _source_schema=obs.native['schema'])
            name=raw['decision']
            if name in NEW_DECISIONS:
                raw['decision']='effect_choice'
                context_extra=dict(context_extra or {}, **{'runtime.'+name:True})
            obs=obs._replace(native=raw) if hasattr(obs,'_replace') else replace(obs,native=raw)
        return obs, choices, context_extra, local_extra, semantic_rows, semantic_audit, ability_groups, ability_unique

    def encode(self, obs, *, choices=None, context_extra=None, local_extra=None):
        obs, choices, context_extra, local_extra, semantic_rows, semantic_audit, ability_groups, ability_unique = self.prepare(
            obs, choices=choices, context_extra=context_extra, local_extra=local_extra)
        encoded = self.base.encode(obs, choices=choices)
        record = encoded.arrays['_compact']
        # Base enrichment may add visible choice-pool objects. Use its ordering.
        from ..neural.standard_choice_features import _choice_objects, _with_visible_objects
        observed = _with_visible_objects(obs, _choice_objects(obs, choices))
        objects = list(observed.objects.values())
        nodes = [[0.] * NODE_EXTRA for _ in range(len(record.nodes[0]) - 1)]
        for index, player in enumerate(sorted(observed.players, key=lambda p:p.id!=observed.actor), 1):
            counters = normalize_runtime_counters(player.native.get('counters'))
            counters.update({str(row['kind']).lower():row['count'] for row in player.native.get('other_counters',())})
            counters.setdefault('poison', player.native.get('poison_counters'))
            flags = dict(player.native.get('_native_flags') or {})
            nodes[index] = extra(flags, NODE_FLAGS) + [numeric(counters.get(name))[0] for name in NODE_COUNTERS]
        for index, obj in enumerate(objects, 1 + len(observed.players)):
            properties = obj.properties
            flags = dict(properties.get('_native_flags') or {})
            flags['unknown_identity'] = self.base.identity_id(visible_identity(properties)) == 0
            flags['face_down'] = bool(properties.get('hideInfo') or properties.get('faceDown'))
            counters = normalize_runtime_counters(properties.get('counters'))
            # Named counts use sparse nonzero values and one per-object
            # completeness flag, rather than hundreds of known-zero columns.
            nodes[index] = (extra(flags, NODE_FLAGS)
                            + [numeric(counters.get(name))[0] for name in NODE_COUNTERS])
        unknown_controllers={index for index,obj in enumerate(objects,1+len(observed.players))
                             if (obj.properties.get('_native_flags') or {}).get('controller_unknown')}
        if unknown_controllers:
            # A missing owner is not an asserted controller relation to self.
            keep=np.asarray([not (int(edge[0]) in unknown_controllers and edge[2]==0) for edge in record.edges],bool)
            record=replace(record,edges=record.edges[keep])
        context = dict(state_complete=True)
        context.update(obs.native.get('_native_context') or {})
        context.update(context_extra or {})
        context = canonical_context(obs.native['decision'], context)
        local_extra = local_extra or [{} for _ in choices]
        if len(local_extra) != len(choices):
            raise ValueError('Candidate feature count differs')
        local_extra = [dict(finish=action['kind'].startswith('Finish'), **row)
                       if 'finish' not in row else row
                       for (_, action), row in zip(choices, local_extra, strict=True)]
        record = NativeDecision(**record.__dict__, identity_count=len(self.cards),
                                ability_group_ids=ability_groups, ability_unique_ids=ability_unique,
                                semantic_audit=tuple(semantic_audit))
        record = replace(record,
            nodes=append_columns(record.nodes, nodes, base.ROLE),
            local=append_columns(record.local, [extra(row, LOCAL_FLAGS, LOCAL_NUMBERS)
                                               for row in local_extra], base.LOCAL),
            context=append_columns(record.context, [extra(context, CONTEXT_FLAGS, CONTEXT_NUMBERS)],
                                   base.SPEC['context']))
        splits, columns, values = record.local
        next_columns, next_values, next_splits = [], [], [0]
        for index, semantic in enumerate(semantic_rows):
            start, end = splits[index:index+2]
            next_columns.extend(columns[start:end]); next_values.extend(values[start:end])
            for column, value in semantic:
                next_columns.append(base.LOCAL + LOCAL_SCALAR_EXTRA + column)
                next_values.append(value)
            next_splits.append(len(next_columns))
        record.local = (np.asarray(next_splits, np.int32), np.asarray(next_columns, np.int32),
                        np.asarray(next_values, np.float32))
        if obs.native.get('_unknown_step'):
            splits, columns, values = record.context
            keep = columns >= len(STEPS)
            record.context = (np.asarray([0, int(keep.sum())], np.int32), columns[keep], values[keep])
        encoded.arrays['_compact'] = self.decklist_decision(record, obs.native)
        return encoded


def observation(arrays):
    record = arrays.get('_compact')
    if not isinstance(record, NativeDecision):
        raise ValueError('Native Hartford policy requires its matching adapter')
    return dict(_compact=record, candidate_mask=np.ones(len(record.roles), bool))


def decision(arrays):
    return observation(arrays)['_compact']


class PackedBuilder(base.PackedBuilder):
    def __init__(self, max_bytes=None):
        super().__init__(max_bytes)
        self.input_format = None
        self.visibility_mode = None
        self.deck_parts = {key: [] for key in decklists.ARRAYS}
        self.identities = []
        self.ability_groups = []
        self.ability_unique = []

    def append(self, record, *, action=None):
        if not isinstance(record, NativeDecision):
            raise ValueError('Cannot mix Hartford feature representations')
        if self.input_format is None:
            self.input_format = record.input_format
            self.visibility_mode = getattr(record, 'visibility_mode', None)
        if (record.input_format != self.input_format
                or getattr(record, 'visibility_mode', None) != self.visibility_mode):
            raise ValueError('Cannot mix feature schemas or visibility arms in a packed batch')
        if isinstance(record, DecklistDecision):
            statuses = [decklists.STATUS.index(s) for s in decklists.ARM_STATUS[record.visibility_mode]]
            splits = record.deck_splits
            ids, counts = record.deck_card_ids, record.deck_copy_counts
            if (not np.array_equal(record.deck_status, statuses) or splits.shape != (3,)
                    or splits[0] != 0 or not 0 <= splits[1] <= splits[2] == len(ids)
                    or ids.shape != (len(ids),) or counts.shape != ids.shape
                    or any(getattr(record, k).dtype != np.int32 for k in decklists.ARRAYS)
                    or np.any(counts <= 0) or np.any(ids <= 0) or np.any(ids > record.identity_count)):
                raise ValueError('Invalid packed decklist evidence')
            for side, length in enumerate(np.diff(splits)):
                if ((statuses[side] == 0 and length) or (statuses[side] == 2 and not length)
                        or np.any(np.diff(ids[splits[side]:splits[side+1]]) <= 0)):
                    raise ValueError('Invalid deck identities for disclosure status')
            for key, parts in self.deck_parts.items():
                array = getattr(record, key)
                parts.append(np.diff(array) if key == 'deck_splits' else array.copy())
                self.bytes += array.nbytes
        ids = record.identity_ids
        if np.any(ids < 0) or np.any(ids > record.identity_count):
            raise ValueError('Native card identity outside vocabulary')
        if any(np.any(columns >= width) or np.any(columns < 0)
               for (_, columns, _), width in ((record.nodes, ROLE), (record.local, LOCAL),
                                               (record.context, SPEC['context']))):
            raise ValueError('Native feature outside vocabulary')
        super().append(record, action=action)
        self.ability_groups.append(record.ability_group_ids)
        self.ability_unique.append(record.ability_unique_ids)
        self.bytes += record.ability_group_ids.nbytes + record.ability_unique_ids.nbytes
        self.identities.append((ids.copy(), record.identity_base_nodes.copy(),
                                record.identity_roles.copy(), record.identity_context))
        self.bytes += ids.nbytes + record.identity_base_nodes.nbytes + record.identity_roles.nbytes + 4

    def finish(self):
        out = super().finish()
        splits = np.r_[0, np.cumsum([len(r[0]) for r in self.identities])].astype(np.int32)
        out.update(identity_splits=splits,
                   identity_ids=np.concatenate([r[0] for r in self.identities]),
                   identity_base_nodes=np.concatenate([r[1]+out['node_splits'][i]
                                                      for i,r in enumerate(self.identities)]),
                   identity_roles=np.concatenate([r[2]+splits[i] for i,r in enumerate(self.identities)]),
                   identity_context=np.asarray([r[3]+splits[i] for i,r in enumerate(self.identities)], np.int32))
        if self.input_format == DECKLIST_VERSION:
            parts = self.deck_parts
            out.update(deck_status=np.stack(parts['deck_status']),
                       deck_splits=np.r_[0, np.cumsum(np.concatenate(parts['deck_splits']))].astype(np.int32),
                       deck_card_ids=np.concatenate(parts['deck_card_ids']),
                       deck_copy_counts=np.concatenate(parts['deck_copy_counts']),
                       deck_schema_version=np.asarray([decklists.SCHEMA], np.int32))
        out['source_ability_group'] = np.concatenate(self.ability_groups)
        out['source_ability_unique'] = np.concatenate(self.ability_unique)
        if (self.input_format == DECKLIST_VERSION and self.max_bytes is not None
                and sum(array.nbytes for array in out.values()) > self.max_bytes):
            raise ValueError('Decklist rollout exceeds its declared input budget')
        return out


def pack(records):
    builder = PackedBuilder()
    for record in records: builder.append(record)
    return builder.finish()
