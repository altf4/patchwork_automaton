"""Rust numerical construction of exact Hartford-v4 live inputs.

Legal responses, semantic lookup and numeric factorization retain their existing
shared contracts. Rust constructs entities, sparse rows, graphs, identities and
action references in process and returns owned zero-copy numerical buffers.
"""
import ctypes as C
from collections.abc import Mapping
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import numpy as np

from .hartford_native_features import NativeEncoder, NativeDecision, VERSION, DECKLIST_VERSION
from . import decklist_features as decklists
from ..neural.rustmage_features import EncodedRustDecision
from ..neural.compact_standard import SPEC as BASE_SPEC


_DIRECT_PROJECTION_FIELDS = frozenset(('schema', '_source_schema', 'decision'))
_MISSING = object()


class _View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('length', C.c_size_t),
                ('rows', C.c_size_t), ('cols', C.c_size_t),
                ('dtype', C.c_uint32), ('key', C.c_uint32)]


def library_path():
    root = Path(__file__).resolve().parents[3]
    filename = {'linux':'libpatchwork_replay_converter.so', 'darwin':'libpatchwork_replay_converter.dylib',
                'win32':'patchwork_replay_converter.dll'}[sys.platform]
    return Path(os.environ.get('PATCHWORK_NATIVE_ENCODER_LIBRARY',
        root/'.local/replay-converter-target/release'/filename)).resolve()


@lru_cache(maxsize=1)
def library():
    path = library_path()
    if not path.is_file():
        raise FileNotFoundError(f'Native v4 encoder missing: {path}; run python3 scripts/build-replay-converter.py')
    lib = C.CDLL(str(path))
    for name, args, result in [
        ('pn_version', [], C.c_uint32), ('pn_error', [], C.c_char_p),
        ('pn_configure', [C.c_char_p, C.c_size_t], C.c_void_p),
        ('pn_encode', [C.c_void_p, C.c_char_p, C.c_size_t], C.c_void_p),
        ('pn_views', [C.c_void_p, C.POINTER(C.c_size_t)], C.POINTER(_View)),
        ('pn_free', [C.c_void_p], None), ('pn_context_free', [C.c_void_p], None)]:
        fn=getattr(lib,name);fn.argtypes=args;fn.restype=result
    if lib.pn_version()!=1:
        raise ValueError('Unsupported native v4 encoder ABI')
    encode_direct = getattr(lib, 'pn_encode_direct', None)
    if encode_direct is not None:
        encode_direct.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]
        encode_direct.restype = C.c_void_p
    return lib


def check(lib, value):
    if not value:
        raise ValueError(lib.pn_error().decode())
    return value


def _json_value(value):
    if isinstance(value,Mapping):return dict(value)
    if isinstance(value,np.generic):return value.item()
    raise TypeError('Unsupported native input value: '+type(value).__name__)


def _direct_projection(source, prepared):
    if prepared is source:
        return {}
    if not isinstance(prepared, dict):
        return None
    # prepare() projects a few root fields and shares all other values. A
    # changed field or deletion outside that projection needs the full payload.
    overrides = {}
    added = 0
    for key, value in prepared.items():
        previous = source.get(key, _MISSING)
        if previous is value:
            continue
        if key not in _DIRECT_PROJECTION_FIELDS:
            return None
        overrides[key] = value
        added += previous is _MISSING
    return overrides if len(prepared) == len(source) + added else None


@lru_cache(maxsize=4)
def configure(cards):
    from .converter_config import configuration
    config=configuration(cards,live=True)
    payload=json.dumps(config,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    lib=library()
    return _Context(lib,check(lib,lib.pn_configure(payload,len(payload))))


class _Context:
    def __init__(self,lib,pointer):self.lib,self.pointer=lib,pointer
    def __del__(self):
        if self.pointer:self.lib.pn_context_free(self.pointer)


class _Owner:
    def __init__(self,lib,pointer):self.lib,self.pointer=lib,pointer
    def __del__(self):
        if self.pointer:
            self.lib.pn_free(self.pointer);self.pointer=None


def buffers(lib,pointer):
    owner=_Owner(lib,check(lib,pointer));count=C.c_size_t()
    views=check(lib,lib.pn_views(owner.pointer,C.byref(count)))
    out={}
    for v in views[:count.value]:
        storage=((C.c_int32,C.c_float,C.c_int64)[v.dtype]*v.length).from_address(v.data)
        storage._allocation_owner=owner
        array=np.ctypeslib.as_array(storage)
        if v.cols:array=array.reshape(v.rows,v.cols)
        array.flags.writeable=False
        out[v.key]=array
    return out


class RustNativeEncoder(NativeEncoder):
    implementation='rust-live-sparse-v1'

    def __init__(self,cards,*,verify=False,**kwargs):
        super().__init__(cards,**kwargs)
        self.verify=verify
        self.context=configure(self.cards)
        self.lib=self.context.lib
        self._encode_direct = getattr(self.lib, 'pn_encode_direct', None)

    def encode(self,obs,*,choices=None,context_extra=None,local_extra=None):
        source = obs.native
        raw_json = getattr(source, 'direct_json', None) if self._encode_direct else None
        obs,choices,context_extra,local_extra,semantics,audits,groups,unique=self.prepare(
            obs,choices=choices,context_extra=context_extra,local_extra=local_extra)
        actions=[dict(a,permission=None) if a.get('kind')=='AnnounceSneak' and 'permission' not in a else a
                 for _,a in choices]
        request = dict(actions=actions,extras=local_extra,
            context=context_extra or {},semantics=semantics,audits=audits,
            ability_groups=groups.tolist(),ability_unique=unique.tolist())
        projection = _direct_projection(source, obs.native) if isinstance(raw_json, bytes) else None
        if projection is None:
            request = dict(raw=obs.native, **request)
        else:
            request['raw_projection'] = projection
        payload=json.dumps(request,
            separators=(',',':'),ensure_ascii=False,allow_nan=False,default=_json_value).encode()
        if projection is None:
            pointer = self.lib.pn_encode(self.context.pointer, payload, len(payload))
        else:
            pointer = self._encode_direct(self.context.pointer, raw_json, len(raw_json), payload, len(payload))
        b=buffers(self.lib,pointer)
        board,action,kind,identity_context=map(int,b[18])
        count=len(actions)
        # Preserve diagnostic accounting without allocating the dense tensors.
        dense_bytes=(4*board*(BASE_SPEC['entities']+BASE_SPEC['semantics'])+6*board
            +16*board*board+4*BASE_SPEC['context']+4*count*BASE_SPEC['candidates']
            +4*count*board+count+4*BASE_SPEC['candidates']+4*BASE_SPEC['history']+5)
        record=NativeDecision(nodes=(b[0],b[1],b[2]),local=(b[3],b[4],b[5]),context=(b[6],b[7],b[8]),
            roles=b[9],edges=b[10],refs=b[11],ref_values=b[12],board_nodes=board,action=action,deck=0,kind=kind,
            dense_bytes=dense_bytes,identity_ids=b[13],identity_base_nodes=b[14],identity_roles=b[15],
            identity_context=identity_context,identity_count=len(self.cards),ability_group_ids=b[16],
            ability_unique_ids=b[17],semantic_audit=tuple(audits))
        record = self.decklist_decision(record, obs.native)
        result=EncodedRustDecision(dict(_compact=record,candidate_mask=np.ones(len(actions),bool)),
            tuple(r for r,_ in choices),tuple(actions),obs.decision.token)
        return result


def encoder(cards,**kwargs):
    backend=os.environ.get('PATCHWORK_NATIVE_ENCODER','rust')
    if backend=='python':return NativeEncoder(cards,**kwargs)
    if backend not in ('rust','verify'):raise ValueError('PATCHWORK_NATIVE_ENCODER must be rust, verify or python')
    if backend=='verify':return VerifiedEncoder(cards,**kwargs)
    return RustNativeEncoder(cards,**kwargs)


class VerifiedEncoder(RustNativeEncoder):
    """Disposable acceptance mode: check every live input against Python."""
    def encode(self,obs,**kwargs):
        try:return self._checked(obs,**kwargs)
        except Exception:
            directory=os.environ.get('PATCHWORK_NATIVE_PARITY_FAILURE_DIR')
            if directory:
                import time
                target=Path(directory);target.mkdir(parents=True,exist_ok=True)
                choices=kwargs.get('choices') or self.expand_options(obs.decision)
                (target/f'{os.getpid()}-{time.time_ns()}.json').write_text(json.dumps(dict(
                    raw=obs.native,actions=[a for _,a in choices],context=kwargs.get('context_extra'),
                    extras=kwargs.get('local_extra'),cards=self.cards),default=_json_value,allow_nan=False))
            raise

    def _checked(self,obs,**kwargs):
        actual=super().encode(obs,**kwargs)
        expected=NativeEncoder.encode(self,obs,**kwargs)
        left,right=actual.arrays['_compact'],expected.arrays['_compact']
        if actual.responses!=expected.responses or actual.actions!=expected.actions:
            raise ValueError('Native playback changed legal response ordering')
        for name in ('nodes','local','context'):
            for a,b in zip(getattr(left,name),getattr(right,name),strict=True):
                np.testing.assert_array_equal(a,b,err_msg='Live native parity: '+name)
        for name in ('roles','edges','refs','ref_values','identity_ids','identity_base_nodes','identity_roles',
                     'identity_context','board_nodes','kind','ability_group_ids','ability_unique_ids'):
            np.testing.assert_array_equal(getattr(left,name),getattr(right,name),err_msg='Live native parity: '+name)
        if self.visibility_mode is not None:
            for name in decklists.ARRAYS:
                np.testing.assert_array_equal(getattr(left, name), getattr(right, name),
                                              err_msg='Live native parity: '+name)
        return actual


def warm_worker(model):
    """Initialize read-only tables before disposable game children fork."""
    if getattr(model,'input_format',None) in (VERSION, DECKLIST_VERSION):
        prepared=encoder(tuple(model.native_cards), visibility_mode=getattr(model, 'visibility_mode', None))
        if isinstance(prepared,RustNativeEncoder) and sys.platform=='linux':
            # JSON dictionary export is transient. Return its freed allocator
            # pages before 48 workers fork disposable games; retain the actual
            # immutable Rust context and shared Python semantic dictionaries.
            from ..neural.host_memory import HostMemoryReclaimer
            HostMemoryReclaimer().release('native_worker_initialized')
