"""Install the reviewed forced-choice API into an exported RustMage snapshot.

Never run against a Git checkout. The marker records the exact extension hash;
the surrounding engine and all rule application code remain unchanged.
"""
import hashlib
from pathlib import Path


def patch_engine(snapshot, methods_path=None):
    snapshot = Path(snapshot)
    if (snapshot / '.git').exists():
        raise ValueError('Forced-choice overlay requires an exported snapshot')
    methods_path = methods_path or Path(__file__).resolve().parents[1] / 'native/direct-standard/forced-engine-methods.rs'
    methods = Path(methods_path).read_text()
    source = snapshot / 'crates/engine/src/engine.rs'
    if not source.is_file():
        source = snapshot / 'src/engine.rs'
    text = source.read_text()
    anchor = '    pub fn outcome(&self) -> Option<Outcome> {'
    if methods not in text:
        if 'pub fn forced_action(' in text or 'pub fn turn_number(' in text:
            raise ValueError('Existing forced-choice API differs; preserve and review it')
        if text.count(anchor) != 1:
            raise ValueError('Engine overlay anchor is not unique')
        source.write_text(text.replace(anchor, methods + anchor, 1))
    record = dict(methods_sha256=hashlib.sha256(methods.encode()).hexdigest(),
                  engine_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return record


if __name__ == '__main__':
    import json
    import sys
    print(json.dumps(patch_engine(sys.argv[1]), sort_keys=True))
