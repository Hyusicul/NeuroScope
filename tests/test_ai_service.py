import json

import pytest

import ai_service as svc

MGR = {"uid": "m1", "role": "manager"}
REV = {"uid": "r1", "role": "reviewer"}
OTHER = {"uid": "r2", "role": "reviewer"}
REG = {"uid": "g1", "role": "registrar"}
ZERO = {k: 0 for k in svc.MTA_ITEMS}


def study(status, assignee="r1", lock=None, report=None):
    if report is None and status in ("submitted", "completed"):
        report = {"text": "판독 요약", "author_uid": assignee}
    return {"workflow": {"status": status, "revision": 3, "assignee_uid": assignee, "lock_owner": lock,
                         "report": report}}


def summary(ratio=0.2, pct=0.75, evans=0.25):
    return {"status": "success", "volumes_ml": {"hippocampus_left": 4.0, "hippocampus_right": 4.0},
            "volumes_pct": {"hippocampus_total": pct},
            "mta": {"available": True, "index": {"left": {"ratio": ratio}, "right": {"ratio": ratio}}},
            "evans": {"available": True, "evans_index": evans, "cutoff": 0.3, "above_cutoff": evans > 0.3,
                      "interpretation": "해석"}}


def test_missing_workflow_is_received():
    assert svc.workflow_of({})["status"] == "received"
    assert not svc.can_run({}, MGR)


@pytest.mark.parametrize("status", ["qc_complete", "assigned", "reading"])
def test_run_allowed_for_manager_and_assignee(status):
    assert svc.can_run(study(status), MGR)
    assert svc.can_run(study(status), REV)
    assert not svc.can_run(study(status), OTHER)
    assert not svc.can_run(study(status), REG)


@pytest.mark.parametrize("status", ["received", "submitted", "completed"])
def test_run_denied_outside_run_statuses(status):
    assert not svc.can_run(study(status), MGR)


def test_reading_requires_lock_owner_in_reading():
    assert svc.can_edit_reading(study("reading", lock="r1"), REV)
    assert not svc.can_edit_reading(study("reading", lock=None), REV)
    assert not svc.can_edit_reading(study("assigned"), REV)
    assert not svc.can_edit_reading(study("submitted", lock="r1"), REV)
    assert not svc.can_edit_reading(study("reading", lock="m1"), MGR)


def test_ai_hidden_until_submitted():
    for status in ("qc_complete", "assigned", "reading"):
        assert not svc.ai_visible(study(status, lock="r1"), REV)
        assert not svc.ai_visible(study(status), MGR)
    for status in ("submitted", "completed"):
        assert svc.ai_visible(study(status), REV)
        assert svc.ai_visible(study(status), MGR)
        assert not svc.ai_visible(study(status), OTHER)
        assert not svc.ai_visible(study(status), REG)


@pytest.mark.parametrize("value,expected", [("075Y", 75), ("018M", 1), ("010D", None), ("", None),
                                            (None, None), ("75", None), ("200Y", None)])
def test_parse_dicom_age(value, expected):
    assert svc.parse_dicom_age(value) == expected


def test_build_reading_scores_and_nph_pattern():
    left = {"choroid_fissure": 2, "temporal_horn": 2, "hippocampal_height": 2}
    r = svc.build_reading(left, ZERO, 80, {"ventricle_enlarged": True, "tight_convexity": True,
                                           "sylvian_dilated": True, "callosal_angle_acute": True})
    assert r["mta"]["left"] == 3 and r["mta"]["right"] == 0
    assert r["mta"]["cutoff"] == 3 and r["mta"]["above_cutoff"] is True
    assert r["nph_pattern"] is True
    json.dumps(r, allow_nan=False)


def test_build_reading_nph_pattern_needs_ventricle_enlarged():
    r = svc.build_reading(ZERO, ZERO, None, {"tight_convexity": True, "sylvian_dilated": True,
                                             "callosal_angle_acute": True})
    assert r["nph_pattern"] is False and r["mta"]["cutoff"] is None


def test_build_reading_rejects_bad_input():
    with pytest.raises(svc.AIServiceError):
        svc.build_reading({"choroid_fissure": 5, "temporal_horn": 0, "hippocampal_height": 0}, ZERO, 70, {})
    with pytest.raises(svc.AIServiceError):
        svc.build_reading(ZERO, ZERO, 70, {"unknown": True})
    with pytest.raises(svc.AIServiceError):
        svc.build_reading(ZERO, ZERO, 70, {}, memo="x" * (svc.MEMO_MAX + 1))


def test_inconsistent_items_flagged():
    odd = {"choroid_fissure": 0, "temporal_horn": 0, "hippocampal_height": 3}
    r = svc.build_reading(odd, ZERO, 70, {})
    assert r["mta"]["consistent"] is False and r["mta"]["notes"]


def test_inconsistent_notes_name_each_side():
    odd = {"choroid_fissure": 2, "temporal_horn": 3, "hippocampal_height": 3}
    r = svc.build_reading(odd, odd, 78, {})
    notes = r["mta"]["notes"]
    assert len(notes) == 2 and len(set(notes)) == 2
    assert notes[0].startswith("환자 오른쪽: ") and notes[1].startswith("환자 왼쪽: ")
    only_left = svc.build_reading(odd, ZERO, 78, {})["mta"]["notes"]
    assert len(only_left) == 1 and only_left[0].startswith("환자 왼쪽: ")


def test_summarize_drops_paths_and_rejects_nan():
    res = {"status": "success", "model": "SynthSeg 1.0", "volumes_ml": {"a": 1.0}, "volumes_pct": {},
           "segmentation_path": "/secret/path.nii.gz", "nifti_path": "/x.nii.gz",
           "mta": {"available": True, "slice": {"axis": 1, "reference": "/x.nii.gz"}, "index": {}},
           "evans": {"available": True, "evans_index": 0.25, "lines": {"a": [[0, 0, 0]]},
                     "slice": {"axis": 2, "reference": "/x"}}, "inference_time_sec": 15.0}
    s = svc.summarize_result(res)
    text = json.dumps(s)
    assert "/secret" not in text and "reference" not in text and "lines" not in text
    res["volumes_ml"]["a"] = float("nan")
    with pytest.raises(svc.AIServiceError):
        svc.summarize_result(res)
    assert svc.summarize_result({"status": "error", "message": "boom"}) == {"status": "error", "message": "boom"}


def test_compare_agreement_and_disagreement():
    normal = svc.build_reading(ZERO, ZERO, 80, {})
    rows = {r["항목"]: r for r in svc.compare(normal, summary(ratio=0.2, evans=0.25))}
    assert rows["내측 측두엽 위축 (MTA)"]["확인"] == "일치"
    assert rows["뇌실 확대 (Evans index)"]["확인"] == "일치"
    rows = {r["항목"]: r for r in svc.compare(normal, summary(ratio=0.9, evans=0.35))}
    assert rows["내측 측두엽 위축 (MTA)"]["확인"].startswith("방향 다름")
    assert rows["뇌실 확대 (Evans index)"]["확인"].startswith("방향 다름")


def test_compare_without_reading_or_age():
    rows = svc.compare(None, summary())
    assert all(r["판독의"] == "—" for r in rows)
    no_age = svc.build_reading(ZERO, ZERO, None, {})
    assert svc.compare(no_age, summary())[0]["확인"] == "—"


def test_nph_hint():
    assert svc.nph_hint(None, summary(evans=0.25)) is None
    preserved = svc.nph_hint(None, summary(pct=0.72, evans=0.33))
    assert "위축만으로는 설명되지 않을 수" in preserved
    atrophic = svc.nph_hint(None, summary(pct=0.55, evans=0.33))
    assert "위축에 따른 뇌실 확대" in atrophic
    r = svc.build_reading(ZERO, ZERO, 80, {"ventricle_enlarged": True, "tight_convexity": True,
                                          "sylvian_dilated": True, "callosal_angle_acute": True})
    assert "수두증 패턴" in svc.nph_hint(r, summary(pct=0.72, evans=0.33))


def test_invalid_uid_rejected():
    with pytest.raises(svc.AIServiceError):
        svc.reading_id("../etc", "1.2.3")


def test_ai_hidden_without_report():
    assert not svc.ai_visible(study("submitted", report={}), REV)


def test_image_digest_and_staleness():
    d = svc.image_digest(["1.2.3", "1.2.4"])
    assert d == svc.image_digest(["1.2.4", "1.2.3"])            # 순서 무관
    assert d != svc.image_digest(["1.2.3", "1.2.4", "1.2.5"])   # 영상 추가
    assert svc.is_stale({"image_digest": d}, svc.image_digest(["1.2.3"]))
    assert not svc.is_stale({"image_digest": d}, d)
    assert not svc.is_stale({}, d) and not svc.is_stale(None, d) and not svc.is_stale({"image_digest": d}, None)


def test_build_reading_requires_every_item():
    partial = {"choroid_fissure": 1, "temporal_horn": None, "hippocampal_height": 1}
    with pytest.raises(svc.AIServiceError, match="모두 선택"):
        svc.build_reading(partial, ZERO, 70, {})
    with pytest.raises(svc.AIServiceError, match="오른쪽"):
        svc.build_reading(ZERO, {}, 70, {})


def _comparison():
    def bins(flag):
        return [{"bin": b, "position_pct": 4 + 8 * b, "region": "머리", "prior_y_mm": 1.0, "current_y_mm": 2.0,
                 "hippo_change_pct": -30.0 if flag and b == 0 else -1.0, "horn_change_ml": 0.0,
                 "flagged": flag and b == 0, "reasons": ["해마 감소"] if flag and b == 0 else []} for b in range(3)]
    return {"left": {"bins": bins(True)}, "right": {"bins": bins(False)}, "n_bins": 3}


def test_change_bins_hide_numbers_before_submission():
    hidden = svc.change_bins(_comparison(), visible=False)
    assert len(hidden) == 6 and sum(b["flagged"] for b in hidden) == 1
    assert all("hippo_change_pct" not in b and "reasons" not in b for b in hidden)
    shown = svc.change_bins(_comparison(), visible=True)
    assert [b["hippo_change_pct"] for b in shown if b["flagged"]] == [-30.0]


def _long_studies():
    wf = {"status": "reading", "revision": 3, "assignee_uid": "r1", "lock_owner": "r1", "report": None}
    return {"s_now": {"_id": "s_now", "patient_id": "P1", "study_date": "20261210", "workflow": wf},
            "s_old": {"_id": "s_old", "patient_id": "P1", "study_date": "20231210"},
            "s_older": {"_id": "s_older", "patient_id": "P1", "study_date": "20201210"},
            "s_later": {"_id": "s_later", "patient_id": "P1", "study_date": "20270101"},
            "s_other": {"_id": "s_other", "patient_id": "P2", "study_date": "20231210"},
            "s_nodate": {"_id": "s_nodate", "patient_id": "P1", "study_date": ""}}


def test_prior_series_same_patient_earlier_only():
    studies = _long_studies()
    series = [{"series_uid": f"x_{k}", "study_uid": k, "modality": "MR"} for k in studies]
    series.append({"series_uid": "ct", "study_uid": "s_old", "modality": "CT"})
    got = svc.prior_series(studies["s_now"], studies, series, {"uid": "r1", "role": "reviewer"})
    assert [s["series_uid"] for s in got] == ["x_s_old", "x_s_older"]
    assert svc.prior_series({"_id": "a", "patient_id": "P1", "study_date": ""}, studies, series,
                            {"uid": "m1", "role": "manager"}) == []


@pytest.mark.parametrize("user, ok", [({"uid": "r1", "role": "reviewer"}, True),    # 현재 검사 담당 판독의
                                      ({"uid": "m1", "role": "manager"}, True),
                                      ({"uid": "r2", "role": "reviewer"}, False),   # 다른 판독의
                                      ({"uid": "g1", "role": "registrar"}, False),
                                      ({"role": "manager"}, False)])
def test_prior_view_only_for_current_assignee_or_manager(user, ok):
    studies = _long_studies()
    assert svc.can_view_prior(studies["s_now"], studies["s_old"], user) is ok


def test_prior_view_blocks_other_patient_and_bad_ids():
    studies = _long_studies()
    r1 = {"uid": "r1", "role": "reviewer"}
    now = studies["s_now"]
    assert not svc.can_view_prior(now, studies["s_other"], r1)                 # 다른 환자
    assert not svc.can_view_prior(now, studies["s_later"], r1)                 # 더 나중 검사
    assert not svc.can_view_prior(now, now, r1)                                # 자기 자신
    assert not svc.can_view_prior({**now, "patient_id": ""}, {**studies["s_old"], "patient_id": ""}, r1)  # 환자 코드 없음


# ---------- 저장 직전 재확인 (#21 리뷰) ----------
ST, SE = "1.2.3.4", "1.2.3.4.5"
MANAGER = {"uid": "m1", "role": "manager"}
REVIEWER = {"uid": "r1", "role": "reviewer"}


def test_save_allowed_when_state_unchanged():
    page = {**study("assigned"), "study_uid": ST}
    svc.check_save_allowed(page, {"study_uid": ST, "series_uid": SE}, study("assigned"), REVIEWER)


def test_save_rejects_series_of_other_study():
    page = {**study("assigned"), "study_uid": ST}
    with pytest.raises(svc.AIServiceError):
        svc.check_save_allowed(page, {"study_uid": "9.9.9", "series_uid": SE}, study("assigned"), MANAGER)


def test_save_rejects_missing_study():
    page = {**study("assigned"), "study_uid": ST}
    with pytest.raises(svc.AIServiceError):
        svc.check_save_allowed(page, {"study_uid": ST, "series_uid": SE}, None, MANAGER)


@pytest.mark.parametrize("now", [study("assigned", assignee="r2"),   # 분석 중 담당자 변경
                                 study("received"),                  # 분석 중 영상 추가 → 재점검
                                 study("submitted")])                # 분석 중 판독 제출
def test_save_rejected_when_state_changed_during_analysis(now):
    page = {**study("assigned"), "study_uid": ST}
    with pytest.raises(PermissionError):
        svc.check_save_allowed(page, {"study_uid": ST, "series_uid": SE}, now, REVIEWER)


class _Snap:
    def __init__(self, doc): self._doc = doc
    @property
    def exists(self): return self._doc is not None
    def to_dict(self): return dict(self._doc)


class _Ref:
    def __init__(self, db, col, doc_id): self.db, self.col, self.id = db, col, doc_id
    def get(self, transaction=None):
        if transaction is not None:
            transaction.reads.append((self.col, self.id))
        return _Snap(self.db.data.get(self.col, {}).get(self.id))
    def set(self, doc): self.db.data.setdefault(self.col, {})[self.id] = doc


class _Query:
    def __init__(self, docs, f): self.docs, self.f = docs, f
    def limit(self, n): return self
    def stream(self): return (_Snap(d) for d in self.docs.values() if d.get(self.f.field_path) == self.f.value)


class _Col:
    def __init__(self, db, name): self.db, self.name = db, name
    def document(self, doc_id): return _Ref(self.db, self.name, doc_id)
    def where(self, filter): return _Query(self.db.data.get(self.name, {}), filter)


class _Tx:
    def __init__(self): self.reads, self.writes = [], []
    def set(self, ref, doc): self.writes.append((ref.col, ref.id)); ref.set(doc)


class _FakeDB:
    """save_result·save_reading·has_reading에 필요한 만큼만 흉내 낸 Firestore (트랜잭션 포함)."""
    def __init__(self, data): self.data, self.txs = data, []
    def collection(self, name): return _Col(self, name)
    def transaction(self): self.txs.append(_Tx()); return self.txs[-1]


@pytest.fixture
def no_tx_retry(monkeypatch):
    """firestore.transactional을 '한 번 실행'으로 바꿔 트랜잭션 안의 읽기·쓰기를 검사한다."""
    from firebase_admin import firestore
    monkeypatch.setattr(firestore, "transactional", lambda fn: fn)


def _db_with(study_doc, series_study=ST):
    data = {"studies": {ST: study_doc}}
    if series_study is not None:
        data["series"] = {SE: {"study_uid": series_study}}
    return _FakeDB(data)


def test_save_result_checks_and_writes_in_one_transaction(no_tx_retry):
    db = _db_with(study("assigned"))
    page = {**study("assigned"), "study_uid": ST}
    svc.save_result(page, {"study_uid": ST, "series_uid": SE}, MANAGER, summary(), "x.nii.gz", db=db)
    tx = db.txs[-1]
    assert ("studies", ST) in tx.reads and ("series", SE) in tx.reads
    assert tx.writes == [(svc.RESULTS, SE)]
    assert db.data[svc.RESULTS][SE]["study_uid"] == ST


def test_save_result_rejects_state_change_during_analysis(no_tx_retry):
    db = _db_with(study("received"))               # 분석 중 영상 추가 → 재점검
    page = {**study("assigned"), "study_uid": ST}
    with pytest.raises(PermissionError):
        svc.save_result(page, {"study_uid": ST, "series_uid": SE}, MANAGER, summary(), "x.nii.gz", db=db)
    assert SE not in db.data.get(svc.RESULTS, {})


@pytest.mark.parametrize("series_study", [None, "9.9.9"])   # 시리즈 없음 / DB상 다른 검사의 시리즈
def test_save_result_checks_series_link_in_db(no_tx_retry, series_study):
    db = _db_with(study("assigned"), series_study)
    page = {**study("assigned"), "study_uid": ST}
    with pytest.raises(svc.AIServiceError):
        svc.save_result(page, {"study_uid": ST, "series_uid": SE}, MANAGER, summary(), "x.nii.gz", db=db)
    assert SE not in db.data.get(svc.RESULTS, {})


READING = {"left": {}, "right": {}, "memo": ""}


def test_save_reading_checks_series_link_in_db(no_tx_retry):
    reader = {"uid": "r1", "role": "reviewer", "email": "r@x"}
    db = _db_with(study("reading", lock="r1"), series_study="9.9.9")
    with pytest.raises(svc.AIServiceError):
        svc.save_reading(ST, SE, reader, READING, db=db)
    assert svc.READINGS not in db.data
    db.data["series"][SE]["study_uid"] = ST
    svc.save_reading(ST, SE, reader, READING, db=db)
    assert ("series", SE) in db.txs[-1].reads
    assert db.data[svc.READINGS][f"{ST}_{SE}"]["reviewer_uid"] == "r1"


def test_has_reading_only_for_that_study():
    db = _FakeDB({svc.READINGS: {f"{ST}_{SE}": {"study_uid": ST}}})
    assert svc.has_reading(ST, db=db)
    assert not svc.has_reading("1.2.3.9", db=db)


# ---------- 대시보드 AI 진행 상태 ----------

class _TS:
    def __init__(self, t):
        self.t = t

    def timestamp(self):
        return self.t


def _overview_catalog():
    studies = [{**study("assigned"), "study_uid": "s1", "study_date": "20261210"},          # 미실행·실행 가능
               {**study("submitted"), "study_uid": "s2", "study_date": "20231210"},         # 완료 (오래됨)
               {**study("reading"), "study_uid": "s3"},                                     # 완료 (최근)
               {**study("completed"), "study_uid": "s4"},                                   # 미실행·실행 불가
               {**study("assigned", assignee="r2"), "study_uid": "s5"},                     # 다른 판독의
               {**study("assigned"), "study_uid": "s6"}]                                    # 실패
    series = [{"series_uid": f"x{i}", "study_uid": f"s{i}", "patient_id": f"MRI-{i}", "modality": "MR"}
              for i in range(1, 7)]
    series.append({"series_uid": "ct", "study_uid": "s1", "patient_id": "MRI-1", "modality": "CT"})
    results = {"x2": {"status": "success", "created_at": _TS(100), "volumes_ml": {"a": 1.0}},
               "x3": {"status": "success", "created_at": _TS(200)},
               "x6": {"status": "error", "message": "bad_alloc"}}
    return studies, series, results


def test_ai_overview_manager_sees_all_states_in_order():
    rows = svc.ai_overview(*_overview_catalog(), MANAGER)
    # 실행 가능(미실행·실패) → 완료(최근 순) → 실행 불가
    assert [r["series_uid"] for r in rows] == ["x6", "x1", "x5", "x3", "x2", "x4"]
    by = {r["series_uid"]: r for r in rows}
    assert by["x3"]["ai_state"] == "완료" and by["x3"]["runnable"] is False
    assert by["x6"]["ai_state"] == "실패" and by["x6"]["runnable"] is True
    assert by["x1"]["ai_state"] == "미실행" and by["x1"]["runnable"] is True
    assert by["x4"]["runnable"] is False                      # 판독 완료 상태는 실행 불가
    assert "ct" not in by                                     # MR만


def test_ai_overview_hides_numbers_and_scopes_users():
    rows = svc.ai_overview(*_overview_catalog(), MANAGER)
    allowed = {"series_uid", "study_uid", "patient_id", "study_date", "workflow_status", "ai_state",
               "runnable", "analyzed_at"}
    assert all(set(r) == allowed for r in rows)              # 정량 값·경로가 새지 않는다
    mine = {r["series_uid"] for r in svc.ai_overview(*_overview_catalog(), REVIEWER)}
    assert "x5" not in mine and mine == {"x1", "x2", "x3", "x4", "x6"}
    assert svc.ai_overview(*_overview_catalog(), {"uid": "g1", "role": "registrar"}) == []
