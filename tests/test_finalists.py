import numpy as np
import pytest
import torch

from eaimath import qtip_decode
from eaimath.finalists import FINALISTS
from eaimath.week5_restore import decode_entry


def test_deletion_indexes_logical_rows_and_leaves_parent_alone(monkeypatch):
    weight = torch.arange(12).bfloat16().reshape(3, 4).T
    untouched = weight.clone()
    assert not weight.is_contiguous()
    monkeypatch.setattr(qtip_decode, 'decode', lambda e: weight)
    mask = dict(kind='r52_delete', base={'kind':'r48_qtip'}, deleted=torch.tensor([2, 4, 11]))
    actual = decode_entry(mask)
    expected = weight.contiguous().clone()
    expected.view(-1)[[2, 4, 11]] = 0
    assert torch.equal(actual, expected) and torch.equal(weight, untouched)


@pytest.mark.parametrize('bits', [3, 4])
def test_qtip_states_follow_circular_bit_stream(bits):
    words = np.random.default_rng(20).integers(0, 65536, size=(2, 256*bits//16), dtype=np.uint16)
    actual = qtip_decode.states_from_packed(torch.from_numpy(words.view(np.int16)),bits,16)
    for r,row in enumerate(words):
        text = ''.join(f'{int(w):016b}' for w in row)
        doubled = text + text
        expected = [int(doubled[i*bits:i*bits+16],2) for i in range(256)]
        assert actual[r].tolist() == expected


def test_selection_hashes_are_distinct():
    assert set(FINALISTS) == {10, 20}
    assert len({bytes.fromhex(digest) for _,digest in FINALISTS.values()}) == 2
