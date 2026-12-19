"""Check shared input packing without a TensorFlow runtime."""
import multiprocessing as mp
import numpy as np
from shared_transport import encode, decode


def main():
    slot = mp.RawArray('B', 2048)
    source = {'x': np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2],
              'mask': np.array([True, False]),
              'ids': np.arange(8, dtype=np.int32),
              'empty': np.zeros((0, 2), dtype=np.float32)}
    descriptors, _ = encode(source, slot, verify=True)
    result = decode(descriptors, slot, verify=True)
    for key, value in source.items():
        assert result[key].dtype == value.dtype and result[key].shape == value.shape
        assert np.array_equal(result[key], value)
    assert encode({'large': np.ones(3000, dtype=np.float32)}, slot) is None
    result['ids'][0] = 99
    try:
        decode(descriptors, slot, verify=True)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected corruption detection')
    print('Shared-memory array round-trip, overflow, and integrity checks passed.')


if __name__ == '__main__':
    main()
