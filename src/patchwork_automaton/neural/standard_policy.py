"""Standard policy checkpoints use their own explicit action schema."""
from .rustmage_policy import RustMagePolicy
from .standard_features import StandardEncoder
from . import compact_standard_model as registered_compact_models  # noqa: F401
from .compact_dispatch import DECKLIST, HARTFORD


def model_encoder(model):
    if getattr(model,'input_format',None) in HARTFORD:
        from ..replay.hartford_native_features import NativeEncoder
        return NativeEncoder(model.native_cards, visibility_mode=getattr(model, 'visibility_mode', None))
    if getattr(model,'input_format',None)=='sparse-identity-standard-v2':
        from .compact_identity import IdentityEncoder
        return IdentityEncoder()
    return StandardEncoder()


class StandardPolicy(RustMagePolicy):
    def __init__(self, model, encoder=None, **kwargs):
        encoder = encoder or model_encoder(model)
        if getattr(model, 'visibility_mode', None) != getattr(encoder, 'visibility_mode', None):
            raise ValueError('Hartford model and encoder visibility modes differ')
        super().__init__(model, encoder, **kwargs)

    @classmethod
    def load(cls, path, *, encoder=None, **options):
        import json
        from pathlib import Path
        saved=json.loads(Path(path).with_suffix('.manifest.json').read_text())
        if saved.get('representation') in ('arena-hartford-sparse-v1', 'arena-hartford-sparse-v2', 'arena-hartford-sparse-v3', 'arena-hartford-sparse-v4'):
            raise ValueError('Legacy Arena checkpoint predates the v5 staged-attempt features. '
                             'Rebuild the cache and retrain; use the frozen experiment source to reproduce older runs.')
        if saved.get('representation') in HARTFORD:
            from ..replay import hartford_native_model as registered_native_models
            from ..replay.hartford_native_features import NativeEncoder
            mode = saved['visibility_mode'] if saved['representation'] == DECKLIST else None
            encoder=encoder or NativeEncoder(saved['cards'],allow_concede=saved['allow_concede'], visibility_mode=mode)
        if saved.get('representation')=='sparse-identity-standard-v2':
            from . import compact_identity_model as registered_identity_models
            from . import compact_attention_model as registered_attention_models
            from .compact_identity import IdentityEncoder
            encoder=encoder or IdentityEncoder()
        return super().load(path, encoder=encoder or StandardEncoder(), **options)
