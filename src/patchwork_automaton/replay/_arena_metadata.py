"""Read the text Arena tables without invalidating existing encoder contracts."""
import hashlib
from importlib.resources import files
import json


# Older encoder manifests fingerprinted the compressed bytes. Tie those two
# identities to their exact canonical JSON content, independent of gzip headers,
# platform, whitespace and object key order. New tables use their content digest.
_LEGACY_DIGESTS = {
    # arena-state-metadata
    'a3dfbd4580837b549039db8eaaccf79cbec7ce8dfcde6a45a5f855aadbc65886':
        '65de30744eb5ad4922c8c6af6ae5a806d6639ee1b3b6a16afa3ce70b4029ef50',
    # arena-activation-semantics
    'b73bb803614af031bfefd948d93fa5a8f708b248c4777653b67cdd5114bea5ae':
        '9fe8d42ea18c65848674f442e3107e0971dfe2be7f26be16a50ad76a72b36f1d',
}


def metadata_fingerprint(data):
    canonical = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    return _LEGACY_DIGESTS.get(digest, digest)


def read_metadata(name):
    data = json.loads(files('patchwork_automaton').joinpath('data', name).read_bytes())
    data['sha256'] = metadata_fingerprint(data)
    return data
