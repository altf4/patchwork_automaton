"""Create a deterministic, self-contained inference archive with no replay rows."""

from hashlib import sha256
import gzip
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent


def bundle():
    names = """vocab.json traits.npy calibration.json lists/bank.json lists/bank.npz
    fit/protocol.json fit/best.json fit/best.npz fit/space.json fit/space.npz
    src/patchwork_automaton/belief/shared/protocol.md
    USAGE.md example.py""".split()
    for parent in ('src/patchwork_automaton/belief', 'tests'):
        names.extend(str(f.relative_to(ROOT)) for f in (ROOT / parent).rglob('*.py'))
    if len(names) != len(set(names)):
        raise ValueError('Repeated path')
    blocks = {name: (ROOT / name).read_bytes() for name in sorted(names)}
    blocks['SHA256SUMS'] = ''.join(
        f'{sha256(data).hexdigest()}  {name}\n' for name, data in blocks.items()
    ).encode()
    path = ROOT / 'joint-belief.tar.gz'
    with (
        path.open('wb') as fp,
        gzip.GzipFile(filename='', mode='wb', compresslevel=5, fileobj=fp, mtime=0) as z,
        tarfile.open(mode='w|', fileobj=z, format=tarfile.GNU_FORMAT) as out,
    ):
        for name, raw in blocks.items():
            entry = tarfile.TarInfo('joint-belief/' + name)
            entry.mode = 0o644
            entry.size = len(raw)
            out.addfile(entry, io.BytesIO(raw))
    h = sha256(path.read_bytes()).hexdigest()
    (ROOT / (path.name + '.sha256')).write_text(f'{h}  {path.name}\n')
    print(h, len(names), 'files', path.stat().st_size, 'bytes')


if __name__ == '__main__':
    bundle()
