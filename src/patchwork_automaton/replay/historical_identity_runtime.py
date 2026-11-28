"""Explicit schema-213 compatibility for frozen historical identity opponents.

Only the opponent feature view is projected. Its weights, identity vocabulary,
and engine responses are unchanged. New runtime kinds have no columns in the
old network: the audited role/action projection is deliberately lossy, and this
wrapper must not be described as identical old-policy behavior on novel states.
The native learner never uses this wrapper.
"""
from dataclasses import replace

from ..backends.rustmage import OBSERVATION_SCHEMA
from ..errors import UnsupportedInteraction
from ..neural.compact_identity import IdentityEncoder
from ..neural.standard_features import expand_standard_options
from .runtime_213 import NEW_DECISIONS, RUNTIME_REVISION, RUNTIME_SCHEMA, project_action


VERSION = 'identity-runtime213-v1'
MAX_CANDIDATES = 4096


def contract():
    return dict(version=VERSION, runtime_revision=RUNTIME_REVISION,
                runtime_schema=RUNTIME_SCHEMA, frozen_feature_schema=OBSERVATION_SCHEMA,
                projection='replay.runtime_213.project_action',
                new_decision_alias='effect_choice',
                weights_and_vocabulary_unchanged=True, original_engine_responses=True,
                candidate_policy='complete_enumeration_or_explicit_failure',
                maximum_candidates=MAX_CANDIDATES,
                limitations=[
                    'Novel runtime action and decision kinds use the audited legacy role projection; '
                    'the frozen identity model has no new-kind or provenance feature columns.',
                    'No claim of identical historical behavior on novel runtime states.',
                    'Large numeric/payment domains are enumerated completely up to the declared '
                    'limit; wider domains fail instead of truncating or inventing digit-prefix inputs.',
                ])


class Runtime213IdentityEncoder(IdentityEncoder):
    """Keep the frozen feature manifest; advertise the wrapper separately."""
    runtime_projection = VERSION

    def expand_options(self, decision):
        # Probe one past the capacity so reaching the limit can never silently
        # turn the old deterministic prefix into a claimed complete legal set.
        choices = expand_standard_options(decision, allow_concede=self.allow_concede,
                                          limit=MAX_CANDIDATES + 1)
        if len(choices) > MAX_CANDIDATES:
            raise UnsupportedInteraction(
                f'Historical identity runtime requires more than {MAX_CANDIDATES} candidates; '
                'its frozen model has no validated numeric-factor context')
        return choices

    def encode(self, obs, *, choices=None):
        schema = obs.native['schema']
        from .runtime_225 import uses_frozen_projection
        projected_runtime = uses_frozen_projection(obs.native)
        if schema != OBSERVATION_SCHEMA and not projected_runtime:
            raise UnsupportedInteraction(f'Historical identity runtime does not support schema {schema}')
        choices = self.expand_options(obs.decision) if choices is None else tuple(choices)
        if len(choices) > MAX_CANDIDATES:
            raise UnsupportedInteraction('Historical identity runtime candidate limit exceeded')
        if projected_runtime:
            projected = []
            for response, action in choices:
                action, _ = project_action(action)
                if schema == 225:
                    from .runtime_225 import project_categories
                    action = project_categories(action)
                projected.append((response, action))
            choices = tuple(projected)
            raw = dict(obs.native, schema=OBSERVATION_SCHEMA, _source_schema=schema)
            if raw['decision'] in NEW_DECISIONS:
                raw['decision'] = 'effect_choice'
            obs = obs._replace(native=raw) if hasattr(obs, '_replace') else replace(obs, native=raw)
        return super().encode(obs, choices=choices)


class Runtime227IdentityEncoder(Runtime213IdentityEncoder):
    """Use the same staged-to-legacy action projection as the native encoder.

    The historical model retains its original weights, legal responses and
    missing-feature behavior. Only the scheduled experiment opts into this view.
    """
    runtime_projection = 'identity-runtime227-v1'

    def encode(self, obs, *, choices=None):
        from . import runtime_227
        runtime_227.validate(obs.native)
        choices = self.expand_options(obs.decision) if choices is None else tuple(choices)
        if len(choices) > MAX_CANDIDATES:
            raise UnsupportedInteraction('Historical identity runtime candidate limit exceeded')
        projected = [(response, runtime_227.project_action(action)[0]) for response, action in choices]
        raw = dict(obs.native, schema=OBSERVATION_SCHEMA, _source_schema=runtime_227.RUNTIME_SCHEMA)
        if raw['decision'] in NEW_DECISIONS:
            raw['decision'] = 'effect_choice'
        obs = obs._replace(native=raw) if hasattr(obs, '_replace') else replace(obs, native=raw)
        return IdentityEncoder.encode(self, obs, choices=projected)
