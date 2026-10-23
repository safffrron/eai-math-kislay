import importlib.util
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from eaimath.week5_container import (CEILINGS, assert_exact, decode_bytes, encode_bytes,
    raw_tensor, read_container, write_container)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.uint8, torch.bool])
def test_tensor_roundtrip(tmp_path, dtype):
    tensor = torch.arange(128).reshape(16, 8).to(dtype)
    payload = {'x': tensor, 'empty': torch.empty(0, dtype=dtype), 'scalar': torch.tensor(0, dtype=dtype),
               'shape': (16, 8), 'none': None, 'data': [1, True, 'hello']}
    report = write_container(payload, {'config.json': b'{"test":true}'}, tmp_path/'hf', target=10, candidate='test', effort='fast')
    result, assets, meta = read_container(tmp_path/'hf')
    assert_exact(payload, result)
    assert assets == {'config.json': b'{"test":true}'}
    assert report['exact_roundtrip'] and report['status'] == 'SIZE_PASS'
    assert report['physical_bytes'] >= report['ta_tensor_bytes']
    with safe_open(str(tmp_path/'hf/model.safetensors'), framework='pt') as f:
        assert all(f.get_tensor(k).dtype == torch.uint8 for k in f.keys())
        assert sum(f.get_tensor(k).numel() for k in f.keys()) == report['ta_tensor_bytes']


def test_integrity_and_no_overwrite(tmp_path):
    encoded, desc = encode_bytes(b'abcdef'*4096, effort='balanced')
    assert decode_bytes(encoded, desc) == b'abcdef'*4096
    bad = {**desc, 'sha256': '0'*64}
    with pytest.raises(ValueError, match='integrity'):
        decode_bytes(encoded, bad)
    write_container({'x':torch.ones(10)}, {}, tmp_path/'hf', target=20, candidate='test')
    with pytest.raises(FileExistsError):
        write_container({}, {}, tmp_path/'hf', target=20, candidate='different')


def test_bfloat_negative_zero_bits_preserved(tmp_path):
    t = torch.tensor([0., -0., 1., -1., float('inf')], dtype=torch.bfloat16)
    write_container({'x':t}, {}, tmp_path/'hf', target=10, candidate='test')
    result, _, _ = read_container(tmp_path/'hf')
    assert raw_tensor(t) == raw_tensor(result['x'])


def test_conservative_ceiling():
    for target, ceiling in CEILINGS.items():
        assert ceiling < int(8.0585 * 1024**3 * target/100)


@pytest.mark.parametrize('workers',[2,4])
def test_parallel_lossless_decode_is_bit_exact(tmp_path,workers):
    payload={'fp':torch.tensor([0.,-0.,float('nan'),1.],dtype=torch.bfloat16),
             'nested':[torch.arange(16384).reshape(128,128),{'empty':torch.empty(0)}],
             'tuple':(torch.zeros(4096),torch.ones(4096)), 'meta':'unchanged'}
    assets={'config.json':b'{"x":1}','tokenizer.json':b'abc'*5000}
    write_container(payload,assets,tmp_path/'model',target=20,candidate='parallel')
    serial,sa,sm=read_container(tmp_path/'model')
    parallel,pa,pm=read_container(tmp_path/'model',workers=workers)
    assert_exact(serial,parallel)
    assert (sa,sm)==(pa,pm)


def test_parallel_decode_lookahead_is_bounded_and_errors_propagate():
    from eaimath.week5_container import _parallel_streams
    submitted=[]
    def keys():
        for n in range(100):
            submitted.append(n)
            yield n
    iterator=_parallel_streams(keys(),lambda k:k,4)
    assert next(iterator)==(0,0)
    assert len(submitted)==4
    iterator.close()
    def broken(key):raise ValueError('integrity failed')
    with pytest.raises(ValueError,match='integrity'):
        list(_parallel_streams([0,1],broken,2))


def test_decode_worker_limit(tmp_path):
    for n in (0,17,-1):
        with pytest.raises(ValueError,match='workers'):
            read_container(tmp_path,workers=n)


@pytest.mark.parametrize('bits',range(1,17))
def test_bounded_unpack_matches_bit_plane_reference(bits):
    import numpy as np
    from eaimath.pack import _unpack_uint8_chunked
    for count in (0,1,17,(1<<18)+19):
        packed=np.random.default_rng(bits).integers(0,256,(count*bits+7)//8,dtype=np.uint8)
        planes=np.unpackbits(packed)[:count*bits].reshape(count,bits)
        expected=(planes*(1<<np.arange(bits-1,-1,-1)).astype(np.uint32)).sum(axis=1).astype(np.uint32)
        actual=_unpack_uint8_chunked(packed,bits,count)
        assert np.array_equal(actual,expected)


def test_bounded_unpack_rejects_short_stream():
    import numpy as np
    from eaimath.pack import _unpack_uint8_chunked
    with pytest.raises(ValueError,match='shorter'):
        _unpack_uint8_chunked(np.zeros(1,dtype=np.uint8),3,3)


def test_deployment_identity():
    spec = importlib.util.spec_from_file_location('prepare_w5', Path(__file__).parents[1]/'scripts/183_prepare_week5_candidates.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = {'format':'eaimath-r09-v1','source':{'r35_arm':'ar_200'},'state_dict':{'x':torch.ones(2)},
               'aliases':{},'embedding_predictor':{'x':torch.zeros(1)},'keep_ids':torch.arange(2),
               'report':{'training':'not a runtime asset'}}
    result = module.deploy_payload(payload,'b_ar200')
    assert 'report' not in result and 'state_dict' in result
    payload['source']['r35_arm'] = 'x_gdn'
    with pytest.raises(ValueError, match='AutoRound'):
        module.deploy_payload(payload,'b_ar200')
