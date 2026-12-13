from datetime import datetime, timezone
import pytest
import history_service as h

MANAGER = {'uid': 'm', 'role': 'manager'}
REVIEWER = {'uid': 'r', 'role': 'reviewer'}
OTHER = {'uid': 'x', 'role': 'reviewer'}
REGISTRAR = {'uid': 'g', 'role': 'registrar'}
STUDY = {'patient_id': 'DEMO-1', 'workflow': {'assignee_uid': 'r', 'status': 'submitted', 'revision': 3, 'report': {'text': 'human'}}}

@pytest.mark.parametrize('user,allowed', [(MANAGER, True), (REVIEWER, True), (OTHER, False), (REGISTRAR, False), ({'role':'manager'}, False)])
def test_read_permission(user, allowed):
    assert h.can_read_history(STUDY, user) is allowed


def test_search_and_status():
    rows = {'1': STUDY, '2': {'patient_id':'DEMO-2'}, '3': {'patient_id':'DEMO-3', 'workflow':{'assignee_uid':'x'}}}
    assert [x['study_uid'] for x in h.filter_studies(rows, REVIEWER)] == ['1']
    assert len(h.filter_studies(rows, MANAGER, 'demo-2')) == 1
    assert not h.filter_studies(rows, REVIEWER, status='received')
    with pytest.raises(PermissionError):
        h.filter_studies(rows, REGISTRAR)


def test_kst():
    assert h.format_kst(datetime(2026, 12, 11, 18, tzinfo=timezone.utc)) == '2026-12-12 03:00:00 KST'
    assert h.format_kst(None) == '미기록'


class Doc:
    def __init__(self, uid, value):
        self.id, self.value = uid, value
        self.exists = value is not None
    def to_dict(self): return self.value
    def get(self): return self

class Collection:
    def __init__(self, data): self.data = data
    def document(self, uid): return Doc(uid, self.data.get(uid))
    def stream(self): return [Doc(k, v) for k, v in self.data.items()]

class DB:
    def __init__(self, study):
        self.calls = []
        self.data = {'studies': {'1': study}, 'history': {'h': {'study_uid':'1', 'revision':3, 'action':'submit', 'report':{'text':'human'}}, 'foreign':{'study_uid':'2'}}, 'processing': {'p':{'study_uid':'1'}}, 'ai_results': {'a':{'study_uid':'1', 'status':'success', 'model':'SynthSeg', 'volumes_ml':{'secret': 1}, 'nifti_path':'private'}}}
    def collection(self, name):
        self.calls.append(name)
        return Collection(self.data.get(name, {}))

@pytest.fixture
def fake_query(monkeypatch):
    def query(c, field, value):
        def field_value(row):
            for key in field.split('.'):
                row = row.get(key, {}) if isinstance(row, dict) else {}
            return row
        return Collection({k:v for k,v in c.data.items() if field_value(v)==value})
    monkeypatch.setattr(h, '_query', query)


def test_unauthorized_no_detail_query(fake_query):
    db = DB(STUDY)
    with pytest.raises(PermissionError): h.load_history('1', OTHER, db)
    assert db.calls == ['studies']


def test_registrar_no_db_query(fake_query):
    db = DB(STUDY)
    with pytest.raises(PermissionError): h.load_history('1', REGISTRAR, db)
    assert db.calls == []


def test_submitted_history_metadata_only(fake_query):
    db = DB(STUDY)
    data = h.load_history('1', REVIEWER, db)
    assert [e['id'] for e in data['events']] == ['h']
    assert data['processing'][0]['id'] == 'p'
    assert data['ai_visible']
    assert data['ai_records'][0]['model'] == 'SynthSeg'
    assert 'volumes_ml' not in data['ai_records'][0]
    assert 'nifti_path' not in data['ai_records'][0]

@pytest.mark.parametrize('status,report', [('reading', {'text':'old'}), ('submitted', None), ('assigned', None)])
def test_hidden_ai_not_queried(fake_query, status, report):
    study = {'workflow': {'status':status, 'assignee_uid':'r', 'revision':1, 'report':report}}
    db = DB(study)
    data = h.load_history('1', REVIEWER, db)
    assert not data['ai_visible'] and data['ai_records'] == []
    assert 'ai_results' not in db.calls


def test_reviewer_list_uses_assignment_query(fake_query):
    db = DB(STUDY)
    db.data['studies']['2'] = {'workflow':{'assignee_uid':'x'}}
    assert [r['study_uid'] for r in h.list_studies(REVIEWER, db=db)] == ['1']


def test_revision_change_rejected(fake_query, monkeypatch):
    db = DB(STUDY)
    original = h._authorized_study
    reads = 0
    def changed(*args):
        nonlocal reads
        reads += 1
        result = original(*args)
        if reads == 2:
            return {**result, 'workflow': {**result['workflow'], 'revision':4}}
        return result
    monkeypatch.setattr(h, '_authorized_study', changed)
    with pytest.raises(ValueError, match='변경'): h.load_history('1', REVIEWER, db)



def test_recent_execution_and_reading_metadata(fake_query):
    db = DB(STUDY)
    db.data['ai_results']['a'].update(run_by_uid='m', inference_time_sec=12.5, file_count=156,
                                     synthseg_settings={'crop':160,'fast':True,'path':'private'})
    db.data['ai_readings'] = {'r':{'study_uid':'1','series_uid':'1.2.4','reviewer_uid':'r','memo':'private','left':{'secret':1}},
                              'foreign':{'study_uid':'2','reviewer_uid':'x'}}
    data = h.load_history('1', REVIEWER, db)
    assert data['ai_records'][0]['inference_time_sec'] == 12.5
    assert data['ai_records'][0]['synthseg_settings'] == {'crop':160,'fast':True}
    assert len(data['readings']) == 1
    assert data['readings'][0]['reviewer_uid'] == 'r'
    assert 'memo' not in data['readings'][0] and 'left' not in data['readings'][0]


def test_reading_metadata_hidden_before_submission(fake_query):
    db = DB({'workflow':{'status':'reading','assignee_uid':'r','revision':1}})
    data = h.load_history('1', REVIEWER, db)
    assert data['readings'] == []
    assert 'ai_readings' not in db.calls
