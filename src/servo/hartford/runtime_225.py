"""Pinned schema-225 admission for frozen Hartford features and deck workloads.

The feature manifest remains the training-time schema-213 projection. This
contract admits a newer engine separately and rejects new state families that
the frozen models cannot represent. Raw observations keep their actual schema.
"""
from collections.abc import Mapping
from ..errors import UnsupportedInteraction

RUNTIME_REVISION = '3a2ac6bd054304ca1620eac903c16cf49e789217'
RUNTIME_SCHEMA = 225
CATALOGUE = 'b56ca2fdc323813eb5751bcd116a3fbbddbf20e7a97c224f24e354b88da9fc4a'


def validate(raw):
    if raw.get('schema') != RUNTIME_SCHEMA or raw.get('catalogue') != CATALOGUE:
        raise UnsupportedInteraction('Unvalidated schema-225 RustMage observation')
    for field in ('exiled_copy_grants', 'source_play_uses'):
        if raw.get(field) != []:
            raise UnsupportedInteraction('Frozen Hartford features do not support ' + field)


def uses_frozen_projection(raw):
    from .runtime_213 import RUNTIME_SCHEMA as FROZEN_RUNTIME_SCHEMA
    if raw['schema'] == RUNTIME_SCHEMA:
        validate(raw)
        return True
    return raw['schema'] == FROZEN_RUNTIME_SCHEMA


# These exact new names have no columns in frozen Hartford networks. A null
# category produces all-zero categorical flags, without aliasing another type.
# Execution still uses the original Response and retains every legal option.
NEW_CREATURE_TYPES = frozenset(['Aenar', 'Andorian', 'Android', 'Bajoran', 'Betazoid', 'Bolian', 'Borg', 'Brikar', 'Caitian', 'Cardassian', 'Denobulan', 'Edosian', 'El-Aurian', 'Excalbian', 'Ferengi', 'Gorn', 'Hirogen', 'Illyrian', "Jem'Hadar", 'Kelpien', 'Klingon', 'Kwejian', 'Lanthanite', 'Medusan', 'Melkotian', "Na'kuhl", 'Ocampa', 'Officer', 'Orion', 'Q', 'Romulan', 'Talaxian', 'Talosian', 'Tamarian', 'Tellarite', 'Tholian', 'Tosk', 'Tribble', 'Trill', "Vau-N'Akat", 'Vorta', 'Vulcan', 'Xindi'])

def project_categories(action):
    projected = action
    if action.get("creature_type") in NEW_CREATURE_TYPES:
        projected = dict(projected, creature_type=None)
    value = action.get("value")
    if isinstance(value, Mapping) and value.get("CreatureType") in NEW_CREATURE_TYPES:
        projected = dict(projected, value=dict(value, CreatureType=None))
    return projected
