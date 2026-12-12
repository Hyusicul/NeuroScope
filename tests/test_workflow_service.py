import pytest
from workflow_service import transition, workflow_of, available_actions, WorkflowError

REG = {'uid': 'reg', 'role': 'registrar'}
REV = {'uid': 'rev', 'role': 'reviewer'}
OTHER = {'uid': 'other', 'role': 'reviewer'}
MGR = {'uid': 'mgr', 'role': 'manager'}


def advance(study, actor, action, **kwargs):
    w, event = transition(study, actor, action, workflow_of(study)['revision'], **kwargs)
    return {'workflow': w}, event


def assigned():
    s, _ = advance({}, REG, 'qc')
    s, _ = advance(s, MGR, 'assign', assignee_uid='rev')
    return s


def reading():
    return advance(assigned(), REV, 'start')[0]


def test_legacy_study_received():
    assert workflow_of({'study_uid': '1.2.3'})['status'] == 'received'


def test_end_to_end_and_report_history():
    s = {}
    for actor, action, kwargs in [(REG, 'qc', {}), (MGR, 'assign', {'assignee_uid': 'rev'}),
                                   (REV, 'start', {}), (REV, 'submit', {'report': '모의 판독'}),
                                   (MGR, 'complete', {})]:
        s, event = advance(s, actor, action, **kwargs)
        assert event['revision'] == workflow_of(s)['revision']
    assert workflow_of(s)['status'] == 'completed'
    assert event['report']['text'] == '모의 판독'
    assert workflow_of(s)['lock_owner'] is None


@pytest.mark.parametrize('actor,action', [(REV,'qc'),(REG,'assign'),(MGR,'start'),(REG,'submit'),(REV,'complete')])
def test_wrong_role(actor, action):
    with pytest.raises(PermissionError):
        transition({}, actor, action, 0)


def test_invalid_state():
    with pytest.raises(WorkflowError):
        advance({}, MGR, 'complete')


def test_wrong_assignee():
    with pytest.raises(PermissionError):
        advance(assigned(), OTHER, 'start')


def test_duplicate_start_stale_revision():
    s = assigned()
    old_revision = workflow_of(s)['revision']
    s, _ = advance(s, REV, 'start')
    with pytest.raises(WorkflowError):
        transition(s, REV, 'start', old_revision)


def test_wrong_lock_owner():
    s = reading()
    s['workflow']['lock_owner'] = 'other'
    with pytest.raises(PermissionError):
        advance(s, REV, 'submit', report='memo')


def test_empty_report():
    with pytest.raises(WorkflowError):
        advance(reading(), REV, 'submit', report='  ')


def test_assign_without_uid():
    s, _ = advance({}, REG, 'qc')
    with pytest.raises(WorkflowError):
        advance(s, MGR, 'assign')


def test_unlock_requires_reason():
    with pytest.raises(WorkflowError):
        advance(reading(), MGR, 'unlock')


def test_unlock_and_restart():
    s, _ = advance(reading(), MGR, 'unlock', reason='모의 잠금 해제')
    assert workflow_of(s)['lock_owner'] is None
    s, _ = advance(s, REV, 'start')
    assert workflow_of(s)['lock_owner'] == 'rev'


def test_return_preserves_submitted_snapshot():
    s, prior = advance(reading(), REV, 'submit', report='원문')
    s, _ = advance(s, MGR, 'return', reason='보완')
    s, _ = advance(s, REV, 'start')
    s, _ = advance(s, REV, 'submit', report='수정문')
    assert prior['report']['text'] == '원문'
    assert workflow_of(s)['report']['text'] == '수정문'


def test_rescan():
    s, _ = advance({}, REG, 'qc')
    s, _ = advance(s, REG, 'rescan', reason='품질 확인 필요')
    assert workflow_of(s)['status'] == 'received'


def test_visible_actions():
    s = assigned()
    assert set(available_actions(s, REV)) == {'start', 'rescan_assigned'}
    assert available_actions(s, OTHER) == []
    assert available_actions(s, REG) == []


def test_input_not_modified():
    s = assigned()
    advance(s, REV, 'start')
    assert workflow_of(s)['status'] == 'assigned'

@pytest.mark.parametrize('make,action', [(assigned, 'rescan_assigned'), (reading, 'rescan_reading')])
def test_reviewer_rescan(make, action):
    s = make()
    with pytest.raises(WorkflowError):
        advance(s, REV, action)
    with pytest.raises(PermissionError):
        advance(s, OTHER, action, reason='quality')
    assert action in available_actions(s, REV)
    result, event = advance(s, REV, action, reason='motion')
    w = workflow_of(result)
    assert w['status'] == 'received'
    assert w['assignee_uid'] is None and w['lock_owner'] is None and w['report'] is None
    assert event['reason'] == 'motion'


def test_rescan_wrong_lock_owner():
    s = reading()
    s['workflow']['lock_owner'] = 'other'
    assert 'rescan_reading' not in available_actions(s, REV)
    with pytest.raises(PermissionError):
        advance(s, REV, 'rescan_reading', reason='motion')


@pytest.mark.parametrize('status', ['received','qc_complete','assigned','reading','submitted','completed'])
@pytest.mark.parametrize('actor', [REG, REV, OTHER, MGR, {'uid':'rev','role':'unknown'}, {'role':'manager'}])
def test_ai_visibility(status, actor):
    from workflow_service import ai_visible
    s = {'workflow': {'status':status,'assignee_uid':'rev','report':{'text':'test'}}}
    expected = status in ('submitted','completed') and actor in (REV,MGR)
    assert ai_visible(s, actor) == expected


def test_ai_visibility_requires_submission():
    from workflow_service import ai_visible
    assert not ai_visible({'workflow':{'status':'submitted','assignee_uid':'rev'}}, REV)


@pytest.mark.parametrize('status', ['received','qc_complete','assigned','reading','submitted','completed'])
def test_series_addition_policy(status):
    from workflow_service import series_addition
    s = {'workflow':{'status':status,'revision':7,'assignee_uid':'rev','lock_owner':None,'report':{'text':'old'}}}
    if status in ('reading','submitted','completed'):
        with pytest.raises(WorkflowError):
            series_addition(s, REG)
    else:
        w,e = series_addition(s,REG)
        assert w['status'] == 'received'
        if status == 'received':
            assert e is None and w['revision'] == 7
        else:
            assert e['action'] == 'series_added' and w['revision'] == 8
            assert w['assignee_uid'] is None and w['lock_owner'] is None and w['report'] is None
    assert s['workflow']['status'] == status


def test_series_addition_denied_for_reviewer():
    from workflow_service import series_addition
    with pytest.raises(PermissionError):
        series_addition({}, REV)


@pytest.mark.parametrize('status', ['received','qc_complete','assigned','reading','submitted','completed'])
def test_save_series_policy_integration(monkeypatch, tmp_path, status):
    import dicom_service as ds
    from copy import deepcopy
    from threading import Lock

    study = {'study_uid':'1.2.3','patient_id':'P','source':'Synthetic demo'}
    series = {'study_uid':'1.2.3','series_uid':'1.2.4','patient_id':'P','source':'Synthetic demo',
              'rows':1,'columns':1,'pixel_spacing_mm':[1,1], 'storage_path':'data/dicom/1.2.3/1.2.4'}
    data = {'studies':{'1.2.3':{**study,'workflow':{'status':status,'revision':3,'assignee_uid':'rev'}}}}
    class Snap:
        def __init__(self, value): self.value = deepcopy(value); self.exists = value is not None
        def to_dict(self): return deepcopy(self.value)
    class Ref:
        def __init__(self, collection, key): self.collection, self.key = collection, key
        def get(self, transaction=None): return Snap(data.get(self.collection, {}).get(self.key))
    class Tx:
        def __init__(self): self.ops=[]
        def set(self, ref, value, merge=False): self.ops.append((ref, value, merge))
        def create(self, ref, value): self.ops.append((ref,value,False))
        def commit(self):
            for ref,value,merge in self.ops:
                bucket=data.setdefault(ref.collection,{})
                bucket[ref.key]={**(bucket.get(ref.key,{}) if merge else {}),**value}
    class DB:
        def collection(self, name):
            from types import SimpleNamespace
            return SimpleNamespace(document=lambda key:Ref(name,key))
        def transaction(self): return Tx()
    def transactional(fn):
        def run(tx):
            out=fn(tx); tx.commit(); return out
        return run
    monkeypatch.setattr(ds,'ROOT',tmp_path)
    monkeypatch.setattr(ds,'get_db',lambda:DB())
    monkeypatch.setattr(ds,'registered_sources',lambda db:{'Synthetic demo'})
    monkeypatch.setattr(ds,'storage_lock',lambda:Lock())
    monkeypatch.setattr(ds.firestore,'transactional',transactional)
    target=tmp_path/series['storage_path']/'1.2.5.dcm'
    if status in ('reading','submitted','completed'):
        with pytest.raises(WorkflowError):
            ds.save_series({'patient_id':'P'},study,series,{'1.2.5':b'demo'},REG)
        assert not target.exists()
        assert 'series' not in data and 'history' not in data
    else:
        assert ds.save_series({'patient_id':'P'},study,series,{'1.2.5':b'demo'},REG)==(1,1)
        assert target.read_bytes()==b'demo'
        assert data['studies']['1.2.3']['workflow']['status']=='received'
        assert ('history' in data)==(status!='received')
        assert ds.save_series({'patient_id':'P'},study,series,{'1.2.5':b'demo'},REG)==(0,1)

