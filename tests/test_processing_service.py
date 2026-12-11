import numpy as np
import pytest
from processing_service import authorize, pixel_digest, check_identity, slice_identity, build_record, replay_record

USER = {'uid': 'reviewer-test', 'role': 'reviewer'}

@pytest.mark.parametrize('role', ['registrar', 'unknown', None])
def test_write_denied(role):
    with pytest.raises(PermissionError):
        authorize({'uid': 'test', 'role': role}, write=True)

@pytest.mark.parametrize('role', ['reviewer', 'manager'])
def test_write_allowed(role):
    authorize({'uid': 'test', 'role': role}, write=True)

def test_missing_uid_denied():
    with pytest.raises(PermissionError):
        authorize({'role': 'reviewer'}, write=True)

def test_digest_stable_and_shape_sensitive():
    a = np.arange(16, dtype=np.float32).reshape(4,4)
    assert pixel_digest(a) == pixel_digest(a.copy())
    assert pixel_digest(a) != pixel_digest(a.reshape(2,8))
    a[0,0] = 50
    assert pixel_digest(a) != pixel_digest(np.arange(16).reshape(4,4))

def test_nonfinite_rejected():
    with pytest.raises(ValueError):
        pixel_digest(np.array([[np.nan]]))

def test_changed_source_rejected():
    with pytest.raises(ValueError):
        check_identity({'sop_uid': '1.2'}, {'sop_uid': '1.3'})

@pytest.mark.parametrize('algorithm', ['clahe','bilateral','gaussian','otsu','quality'])
def test_real_algorithm_replay(algorithm):
    from ai import image_processing as ip
    a = np.zeros((64,64), dtype=np.float32)
    a[12:52,12:52] = np.arange(40,dtype=np.float32)[None,:]+30
    before = a.copy()
    identity = slice_identity('1.2.3','1.2.4','1.2.5',a,[1,2])
    record = {'algorithm':algorithm, 'version':ip.VERSION, 'params':ip.resolve_params(algorithm, None),
              'roi':{'x':15,'y':15,'w':12,'h':12}}
    saved = build_record(USER,identity,a,record)
    _, fresh, same = replay_record(USER,saved,identity,a)
    assert same
    assert saved['record']['roi'] == fresh['roi']
    assert np.array_equal(a,before)
    if algorithm in ('clahe','bilateral','gaussian'):
        assert fresh['roi_stats']['before']['area_mm2'] == 288
    with pytest.raises(ValueError):
        replay_record(USER,saved,{**identity,'sop_uid':'1.2.6'},a)
