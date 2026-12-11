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
    assert available_actions(s, REV) == ['start']
    assert available_actions(s, OTHER) == []
    assert available_actions(s, REG) == []


def test_input_not_modified():
    s = assigned()
    advance(s, REV, 'start')
    assert workflow_of(s)['status'] == 'assigned'
