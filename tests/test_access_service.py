import pytest
from access_service import can_read_study, can_save_processing, scoped_catalog, registered_series

R = {'uid':'r','role':'reviewer'}
M = {'uid':'m','role':'manager'}
G = {'uid':'g','role':'registrar'}
X = {'uid':'x','role':'reviewer'}
S = {'study_uid':'1.2.3','patient_id':'p','workflow':{'status':'reading','assignee_uid':'r','lock_owner':'r'}}

@pytest.mark.parametrize('user,read,write', [(R,True,True),(M,True,True),(G,True,False),(X,False,False),({'role':'manager'},False,False)])
def test_scope(user,read,write):
    assert can_read_study(S,user) is read
    assert can_save_processing(S,user) is write

@pytest.mark.parametrize('status',['received','qc_complete','assigned','submitted','completed'])
def test_reviewer_cannot_save_outside_reading(status):
    study = {**S,'workflow':{**S['workflow'],'status':status}}
    assert not can_save_processing(study,R)
    assert can_save_processing(study,M)

def test_wrong_lock():
    assert not can_save_processing({**S,'workflow':{**S['workflow'],'lock_owner':'x'}},R)

def test_catalog_excludes_unassigned_and_cross_patient():
    other = {'study_uid':'1.2.8','patient_id':'q','workflow':{'assignee_uid':'x'}}
    good = {'study_uid':'1.2.3','patient_id':'p','series_uid':'1.2.4'}
    bad = {'study_uid':'1.2.3','patient_id':'q','series_uid':'1.2.5'}
    foreign = {'study_uid':'1.2.8','patient_id':'q','series_uid':'1.2.9'}
    patients = [{'patient_id':'p'},{'patient_id':'q'}]
    assert scoped_catalog(patients,[S,other],[good,bad,foreign],R) == ([patients[0]],[S],[good])

class Doc:
    def __init__(self,value): self.value=value; self.exists=value is not None
    def get(self,transaction=None): return self
    def to_dict(self): return self.value
class Collection:
    def __init__(self,rows): self.rows=rows
    def document(self,uid): return Doc(self.rows.get(uid))
class DB:
    def __init__(self):
        self.data={'studies':{'1.2.3':S},'series':{'1.2.4':{'study_uid':'1.2.3','series_uid':'1.2.4','patient_id':'p'}}}
    def collection(self,name): return Collection(self.data[name])

def test_registered_series():
    db=DB()
    assert registered_series(db,'1.2.3','1.2.4',R,write=True)[0] == S
    with pytest.raises(PermissionError): registered_series(db,'1.2.3','1.2.4',X)
    with pytest.raises(PermissionError): registered_series(db,'1.2.3','1.2.4',G,write=True)
    db.data['series']['1.2.4']['study_uid']='1.2.9'
    with pytest.raises(PermissionError): registered_series(db,'1.2.3','1.2.4',R)

def test_transactional_save_rechecks_live_state(monkeypatch):
    import processing_service as p
    from firebase_admin import firestore
    db=DB()
    writes=[]
    class Ref:
        id='saved'
    class Out:
        def document(self): return Ref()
    original=db.collection
    db.collection=lambda name: Out() if name=='processing' else original(name)
    class Tx:
        def set(self,ref,payload): writes.append(payload)
    db.transaction=lambda: Tx()
    monkeypatch.setattr(firestore,'transactional',lambda f:f)
    monkeypatch.setattr(p,'build_record',lambda *a: {'actor_uid':'r'})
    identity={'study_uid':'1.2.3','series_uid':'1.2.4'}
    assert p.save_record(R,identity,None,None,db)=='saved'
    assert len(writes)==1
    def changed(*a):
        db.data['studies']['1.2.3']={**S,'workflow':{**S['workflow'],'status':'submitted'}}
        return {}
    monkeypatch.setattr(p,'build_record',changed)
    with pytest.raises(PermissionError): p.save_record(R,identity,None,None,db)
    assert len(writes)==1


def test_header_cache_invalidation(tmp_path, monkeypatch):
    import pacs_viewer as v
    from pydicom.dataset import Dataset
    folder=tmp_path
    series={'study_uid':'1.2.3','series_uid':'1.2.4'}
    monkeypatch.setattr(v,'series_directory',lambda s: folder)
    calls=[]
    def read(path, **kwargs):
        calls.append(path.name)
        ds=Dataset()
        ds.StudyInstanceUID='1.2.3'
        ds.SeriesInstanceUID='1.2.4'
        ds.InstanceNumber=len(calls)
        return ds
    monkeypatch.setattr(v.pydicom,'dcmread',read)
    v._ordered_headers_cached.clear()
    (folder/'1.dcm').write_bytes(b'a')
    try:
        assert len(v.ordered_headers(series)[0])==1
        assert len(v.ordered_headers(series)[0])==1
        assert len(calls)==1
        (folder/'1.dcm').write_bytes(b'longer')
        assert len(v.ordered_headers(series)[0])==1
        assert len(calls)==2
        (folder/'2.dcm').write_bytes(b'b')
        assert len(v.ordered_headers(series)[0])==2
        assert len(calls)==4
    finally:
        v._ordered_headers_cached.clear()
