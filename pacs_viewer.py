"""NeuroScope v0.4: shared educational PACS search and native-slice viewer.
Call these pages only after firebase_service.require_login() succeeds.
The existing dicom_service.py storage format is unchanged.
"""
from pathlib import Path
import math

import numpy as np
import pandas as pd
import pydicom
import streamlit as st
from pydicom.pixels import apply_modality_lut
from pydicom.uid import UID
from firebase_service import get_db
from access_service import scoped_catalog, registered_series
from ai.viewer_panel import show_processing_panel
from processing_view import show_processing_history
import ai_service
from nav import AI_SERIES_KEY, go
from workflow_service import STATUS_LABELS

ROOT = Path(__file__).resolve().parent


def collection(name):
    return [{**(doc.to_dict() or {}), '_id': doc.id}
            for doc in get_db().collection(name).stream()]


def load_catalog():
    # Small shared teaching workspace; all authenticated/authorized members
    # can read its de-identified educational records.
    return collection('patients'), collection('studies'), collection('series')


def catalog_or_error(user=None):
    try:
        catalog = load_catalog()
        return scoped_catalog(*catalog, user) if user is not None else catalog
    except Exception as exc:
        st.error(f'Firestore 조회 실패: {type(exc).__name__}')
        return None


def format_date(value):
    value = str(value or '')
    if len(value) == 8 and value.isdigit():
        return f'{value[:4]}-{value[4:6]}-{value[6:]}'
    return value or '미기재'


def series_table(items, studies):
    dates = {s['study_uid']: s.get('study_date', '') for s in studies}
    return pd.DataFrame([
        {'환자 코드': s.get('patient_id', ''),
         '검사 날짜': format_date(dates.get(s.get('study_uid'))),
         '촬영 종류': s.get('modality', 'MR'),
         '영상 수': s.get('file_count', 0),
         '해상도': f"{s.get('rows', '?')} × {s.get('columns', '?')}",
         '데이터 출처': s.get('source', ''),
         '시리즈 UID': s.get('series_uid', '')}
        for s in items
    ])


def time_key(item):
    value = item.get('updated_at')
    return value.timestamp() if hasattr(value, 'timestamp') else 0


def show_dashboard(user):
    st.markdown('<div class="section-label">NEUROSCOPE / OVERVIEW</div>', unsafe_allow_html=True)
    st.title('대시보드')
    st.write('AI 기반 뇌 MRI 정량 분석 및 알츠하이머병 관련 분석 지원 시스템')
    catalog = catalog_or_error(user)
    if catalog is None:
        return
    patients, studies, series = catalog
    a, b, c, d = st.columns(4)
    a.metric('등록 환자', len(patients))
    b.metric('등록 검사', len(studies))
    c.metric('등록 시리즈', len(series))
    d.metric('등록 영상', sum(int(s.get('file_count', 0) or 0) for s in series))
    st.divider()
    left, right = st.columns([5, 3])
    with left:
        st.subheader('최근 등록 영상')
        if series:
            recent = sorted(series, key=time_key, reverse=True)[:5]
            st.dataframe(series_table(recent, studies), hide_index=True, width="stretch")
        else:
            st.markdown('<div class="empty-panel"><div class="empty-icon">▣</div>등록된 의료영상이 없습니다.</div>', unsafe_allow_html=True)
    with right:
        st.subheader('최근 AI 분석')
        show_ai_overview(user, studies, series)
    st.divider()
    st.subheader('주요 서비스 기능')
    for col, title, text in zip(st.columns(3),
            ['의료영상 관리', 'MRI 뷰어', 'AI 정량 분석'],
            ['DICOM 등록 및 환자·검사 검색', '단면 조회 및 밝기·대비 조절', '뇌 구조 분할 및 부피 측정']):
        with col:
            st.markdown(f'<div class="feature-card"><h3>{title}</h3><p>{text}</p></div>', unsafe_allow_html=True)


AI_STATE_BADGE = {'완료': '🟢 완료', '실패': '🔴 실패', '미실행': '⚪ 미실행'}


def show_ai_overview(user, studies, series):
    """검사별 AI 진행 상태와 AI 분석 화면 바로가기. 정량 값은 보여 주지 않는다 (판독 전 비공개)."""
    if user.get('role') not in ('reviewer', 'manager'):
        st.markdown('<div class="empty-panel"><div class="empty-icon">◎</div>'
                    'AI 분석은 판독의·관리자 메뉴에서 실행합니다.</div>', unsafe_allow_html=True)
        return
    try:
        rows = ai_service.ai_overview(studies, series, ai_service.load_results(), user)
    except Exception as exc:
        st.error(f'AI 분석 기록 조회 실패: {type(exc).__name__}')
        return
    if not rows:
        st.markdown('<div class="empty-panel"><div class="empty-icon">◎</div>'
                    '볼 수 있는 MRI 검사가 없습니다.</div>', unsafe_allow_html=True)
        return
    count = {k: sum(r['ai_state'] == k for r in rows) for k in AI_STATE_BADGE}
    st.caption(f"완료 {count['완료']} · 미실행 {count['미실행']} · 실패 {count['실패']} "
               "· 결과 수치는 판독 제출 뒤 AI 분석 화면에서 공개")
    with st.container(height=330):
        for r in rows:
            text, action = st.columns([3, 2], vertical_alignment='center')
            text.markdown(f"**{r['patient_id'][:12]}** · {format_date(r['study_date'])}  \n"
                          f"{AI_STATE_BADGE[r['ai_state']]} · {STATUS_LABELS.get(r['workflow_status'], r['workflow_status'])}")
            uid = r['series_uid']
            if r['runnable']:
                action.button('실행하러 가기', key=f'ai_go_{uid}', type='primary', width='stretch',
                              on_click=go, args=('AI 분석',), kwargs={AI_SERIES_KEY: uid})
            elif r['ai_state'] == '완료':
                action.button('열기', key=f'ai_open_{uid}', width='stretch',
                              on_click=go, args=('AI 분석',), kwargs={AI_SERIES_KEY: uid})
            else:
                action.caption('지금 상태에선 실행 불가')


def show_patients(user):
    st.caption('NEUROSCOPE / PATIENTS')
    st.title('환자 관리')
    st.write('등록된 교육용 환자, 검사, MRI 시리즈를 검색합니다.')
    catalog = catalog_or_error(user)
    if catalog is None:
        return
    patients, studies, series = catalog
    a, b, c = st.columns(3)
    a.metric('등록 환자', len(patients))
    b.metric('등록 검사', len(studies))
    c.metric('등록 시리즈', len(series))
    query = st.text_input('검색', placeholder='환자 코드 · 검사 날짜 · UID · 데이터 출처').strip().casefold()
    date_by_study = {s['study_uid']: s.get('study_date', '') for s in studies}
    filtered = []
    for s in series:
        date = date_by_study.get(s.get('study_uid'), '')
        fields = [s.get(k, '') for k in ('patient_id','study_uid','series_uid','source','modality')]
        fields.extend([date, format_date(date)])
        if not query or query in ' '.join(map(str, fields)).casefold():
            filtered.append(s)
    filtered.sort(key=time_key, reverse=True)
    if not filtered:
        st.info('검색 조건에 맞는 등록 영상이 없습니다.')
        return
    st.dataframe(series_table(filtered, studies), hide_index=True, width="stretch")
    choices = {s['series_uid']: s for s in filtered}
    uid = st.selectbox('조회할 MRI 시리즈', list(choices),
                       format_func=lambda u: series_label(choices[u]))
    try:
        _, selected = registered_series(get_db(), choices[uid]['study_uid'], uid, user)
    except (ValueError, PermissionError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f'검사 조회 실패: {type(exc).__name__}')
        return
    with st.expander('검사 상세 정보', expanded=True):
        st.write('환자 코드:', selected.get('patient_id'))
        st.write('검사 UID:', selected.get('study_uid'))
        st.write('시리즈 UID:', uid)
        st.write('픽셀 간격 (mm):', selected.get('pixel_spacing_mm', []))
        st.write('데이터 출처:', selected.get('source', ''))
    if st.button('MRI 뷰어에 선택한 검사 전달', type='primary', width="stretch"):
        st.session_state['viewer_preselected_uid'] = uid
        st.success('선택했습니다. 왼쪽 메뉴에서 MRI 뷰어를 누르세요.')


def series_label(s):
    return f"{s.get('patient_id', '')} · {s.get('file_count', 0)}장 · UID …{s.get('series_uid', '')[-10:]}"


def series_directory(s):
    study, series = str(s.get('study_uid', '')), str(s.get('series_uid', ''))
    if not study or not series or not UID(study).is_valid or not UID(series).is_valid:
        raise ValueError('올바르지 않은 검사/시리즈 UID입니다.')
    base = (ROOT / 'data' / 'dicom').resolve()
    dest = (base / study / series).resolve()
    expected = ROOT / 'data' / 'dicom' / study / series
    if not dest.is_relative_to(base) or (ROOT / str(s.get('storage_path', ''))).resolve() != dest or expected.resolve() != dest:
        raise ValueError('저장 경로 정보가 일치하지 않습니다.')
    if not dest.is_dir():
        raise FileNotFoundError('현재 컴퓨터에 DICOM 원본이 없습니다. DB만 공유한 경우 원본도 같은 저장 경로에 옮겨야 합니다.')
    return dest


def ordered_headers(s):
    folder = series_directory(s)
    signature = []
    for path in sorted(folder.glob('*.dcm')):
        if not path.is_file() or not path.resolve().is_relative_to(folder):
            continue
        info = path.stat()
        signature.append((path.name, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return _ordered_headers_cached(str(folder), s['study_uid'], s['series_uid'], tuple(signature))


@st.cache_data(max_entries=16, ttl=300, show_spinner=False)
def _ordered_headers_cached(folder_path, study_uid, series_uid, signature):
    folder = Path(folder_path)
    s = {'study_uid': study_uid, 'series_uid': series_uid}
    entries = []
    for name, _, _, _ in signature:
        path = folder / name
        if not path.is_file() or not path.resolve().is_relative_to(folder):
            raise ValueError('영상 파일이 변경되었습니다. 다시 조회하세요.')
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        if str(ds.get('SeriesInstanceUID', '')) != s['series_uid'] or str(ds.get('StudyInstanceUID', '')) != s['study_uid']:
            raise ValueError('저장된 영상의 UID가 등록 정보와 다릅니다.')
        entries.append((path, ds))
    if not entries:
        raise FileNotFoundError('저장 폴더에 DICOM 파일이 없습니다.')
    # Native acquisition slices: sort by projected patient-space position.
    try:
        orientation = np.asarray(entries[0][1].ImageOrientationPatient, dtype=float)
        if orientation.shape != (6,) or not np.isfinite(orientation).all():
            raise ValueError
        normal = np.cross(orientation[:3], orientation[3:])
        if not np.isclose(np.linalg.norm(normal), 1, atol=0.01):
            raise ValueError
        positions = []
        for path, ds in entries:
            ori = np.asarray(ds.ImageOrientationPatient, dtype=float)
            pos = np.asarray(ds.ImagePositionPatient, dtype=float)
            if ori.shape != (6,) or pos.shape != (3,) or not np.isfinite(pos).all() or not np.allclose(ori, orientation, atol=1e-4):
                raise ValueError
            positions.append(float(np.dot(pos, normal)))
        ordered = [entries[i] for i in np.argsort(positions, kind='stable')]
        note = '환자 공간 좌표(ImagePositionPatient) 기준으로 정렬'
        if len(positions) > 1 and np.any(np.diff(sorted(positions)) < 0.001):
            note += ' · 중복 단면 위치가 있어 3D 재구성 전 확인 필요'
        return ordered, note
    except (AttributeError, ValueError, TypeError):
        def instance(entry):
            try:
                return int(entry[1].get('InstanceNumber', 0))
            except (TypeError, ValueError):
                return 0
        return sorted(entries, key=lambda e: (instance(e), e[0].name)), '공간 좌표가 없거나 일치하지 않아 InstanceNumber 기준으로 정렬했습니다. 3D 정량 분석용 정렬은 아닙니다.'


def read_pixels(path):
    ds = pydicom.dcmread(path)
    if int(ds.get('NumberOfFrames', 1)) != 1 or int(ds.get('SamplesPerPixel', 1)) != 1:
        raise ValueError('현재 뷰어는 단일 프레임 회색조 MRI만 지원합니다.')
    arr = np.asarray(apply_modality_lut(ds.pixel_array, ds), dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError('지원하지 않는 픽셀 배열입니다.')
    return ds, arr


def initial_window(arr):
    lo, hi = map(float, np.percentile(arr, [1, 99]))
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    return (lo + hi) / 2, max(hi - lo, 1.)


def window_image(arr, center, width, invert=False):
    if width <= 0 or not math.isfinite(width) or not math.isfinite(center):
        raise ValueError('올바른 밝기·대비 설정이 아닙니다.')
    result = np.rint(np.clip((arr - center) / width + 0.5, 0, 1) * 255).astype(np.uint8)
    return 255 - result if invert else result


def show_viewer(user):
    st.caption('NEUROSCOPE / VIEWER')
    st.title('MRI 뷰어')
    st.write('저장된 DICOM 원본을 불러와 촬영 단면을 확인합니다.')
    catalog = catalog_or_error(user)
    if catalog is None:
        return
    _, _, series = catalog
    choices = {s['series_uid']: s for s in sorted(series, key=time_key, reverse=True)}
    if not choices:
        st.info('먼저 영상 등록 메뉴에서 MRI를 등록하세요.')
        return
    uids = list(choices)
    preset = st.session_state.pop('viewer_preselected_uid', None)
    if preset in choices:
        st.session_state['viewer_series_uid'] = preset
    if st.session_state.get('viewer_series_uid') not in choices:
        st.session_state['viewer_series_uid'] = uids[0]
    uid = st.selectbox('MRI 시리즈', uids, key='viewer_series_uid', format_func=lambda u: series_label(choices[u]))
    s = choices[uid]
    try:
        _, s = registered_series(get_db(), s['study_uid'], uid, user)
        entries, note = ordered_headers(s)
    except (FileNotFoundError, ValueError, PermissionError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f'DICOM 조회 실패: {type(exc).__name__}')
        return
    st.caption(note)
    if len(entries) != int(s.get('file_count', 0)):
        st.warning('Firestore의 영상 수와 실제 파일 수가 다릅니다.')
    if 'synthetic' in str(s.get('source', '')).casefold():
        st.info('가상 테스트 영상입니다. 실제 환자 MRI 또는 AI 성능 검증용 데이터가 아닙니다.')
    if len(entries) > 1:
        index = st.slider('슬라이스 이동', 1, len(entries), (len(entries)+1)//2, key=f'slice_{uid}') - 1
    else:
        index = 0
        st.caption('슬라이스 1 / 1')
    path, _ = entries[index]
    try:
        ds, arr = read_pixels(path)
    except Exception as exc:
        st.error(f'픽셀 읽기 실패: {type(exc).__name__}. 압축 DICOM이면 추가 디코더가 필요할 수 있습니다.')
        return
    center, width = initial_window(arr)
    view, settings = st.columns([2, 1])
    with settings:
        st.subheader('영상 조절')
        # Relative controls: per-slice default window, without changing source pixels.
        brightness = st.slider('밝기', -100, 100, 0, key=f'brightness_{uid}')
        contrast = st.slider('대비', 0.25, 3.0, 1.0, step=0.05, key=f'contrast_{uid}')
        display_width = st.slider('표시 크기 (px)', 200, 800, 450, step=50, key=f'zoom_{uid}')
        reverse = st.checkbox('흑백 반전', key=f'invert_{uid}')
        effective_center = center - brightness / 100 * width
        effective_width = width / contrast
        st.caption(f'Window Center: {effective_center:.1f} / Width: {effective_width:.1f}')
        st.caption('MRI 강도는 HU가 아닙니다. 밝기·대비는 화면에만 적용됩니다.')
        st.metric('현재 단면', f'{index+1} / {len(entries)}')
    with view:
        invert = (str(ds.get('PhotometricInterpretation', '')) == 'MONOCHROME1') ^ reverse
        image = window_image(arr, effective_center, effective_width, invert)
        st.image(image, caption=f'원본 촬영 단면 {index+1} / {len(entries)}', width=display_width, clamp=True)
    with st.expander('DICOM 메타데이터', expanded=True):
        rows = [('환자 코드', s.get('patient_id', '')), ('검사 UID', s['study_uid']), ('시리즈 UID', uid), ('SOP UID', ds.get('SOPInstanceUID', '')), ('Instance Number', ds.get('InstanceNumber', '')), ('해상도', f'{arr.shape[0]} × {arr.shape[1]}'), ('픽셀 간격 (mm)', ds.get('PixelSpacing', '미기재')), ('단면 두께 (mm)', ds.get('SliceThickness', '미기재')), ('환자 공간 위치', ds.get('ImagePositionPatient', '미기재')), ('촬영 방향', ds.get('ImageOrientationPatient', '미기재')), ('데이터 출처', s.get('source', ''))]
        st.dataframe(pd.DataFrame([{'항목': k, '값': str(v)} for k,v in rows]), hide_index=True, width="stretch")
    st.subheader('픽셀 강도 분포')
    counts, edges = np.histogram(arr, bins=40)
    centers = (edges[:-1] + edges[1:]) / 2
    hist = pd.DataFrame({'강도': centers, '픽셀 수': counts})
    st.bar_chart(hist, x='강도', y='픽셀 수')
    st.caption('표시용 영상이 아닌 DICOM에서 읽은 현재 단면의 강도 분포입니다.')
    st.divider()

    st.subheader("영상처리 및 ROI 분석")

    processing_record = show_processing_panel(
        arr,
        key=f"processing_{uid}_{index}",
        pixel_spacing=ds.get("PixelSpacing")
    )

    st.divider()

    show_processing_history(
        user,
        s,
        ds,
        arr,
        processing_record,
        key=f"history_{uid}_{index}"
    )