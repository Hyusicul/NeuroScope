import json

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("streamlit")

from ai import image_processing as ip
from ai import roi_analysis as ra
from ai import viewer_panel as vp


def _phantom():
    rng = np.random.default_rng(0)
    img = np.zeros((64, 64))
    yy, xx = np.mgrid[:64, :64]
    head = (yy - 32) ** 2 + (xx - 32) ** 2 < 24 ** 2
    img[head] = 100
    img[(yy - 32) ** 2 + (xx - 40) ** 2 < 5 ** 2] = 180   # 밝은 병변 모양
    return img + rng.normal(0, 3, img.shape)


def test_draw_rect_outline_only():
    rgb = np.zeros((10, 10, 3), np.uint8)
    out = vp.draw_rect(rgb, {"x": 2, "y": 3, "w": 4, "h": 3})
    yellow = (out == np.array(vp.ROI_COLOR, np.uint8)).all(axis=2)
    assert yellow[3, 2:6].all() and yellow[5, 2:6].all()
    assert yellow[3:6, 2].all() and yellow[3:6, 5].all()
    assert not yellow[4, 3:5].any()          # 안쪽은 비워 둠
    assert not rgb.any()                     # 원본은 그대로


def test_render_otsu_marks_candidates_red():
    res = ip.apply(_phantom(), "otsu", mask=ip.head_mask(_phantom()))
    rgb = vp.render(res)
    assert rgb.shape == (64, 64, 3) and rgb.dtype == np.uint8
    cand = np.asarray(res["output"]) > 0
    assert cand.any()
    assert (rgb[cand, 0] > rgb[cand, 1]).all()      # 후보는 빨간 쪽으로
    assert (rgb[~cand, 0] == rgb[~cand, 1]).all()   # 나머지는 회색


def test_pixel_area():
    assert vp.pixel_area([0.5, 0.5]) == 0.25
    assert vp.pixel_area(None) is None
    assert vp.pixel_area(["a", 1]) is None
    assert vp.pixel_area([0, 1]) is None


def test_record_is_json_safe_and_has_no_arrays():
    img = _phantom()
    res = ip.apply(img, "bilateral")
    roi = vp.default_roi(img.shape)
    cmp = ra.compare(res["input"], res["output"], ra.rect_mask(img.shape, roi), pixel_area_mm2=0.25)
    rec = vp.processing_record(res, roi, cmp)
    text = json.dumps(rec, ensure_ascii=False)
    assert "histogram" not in text
    assert rec["version"] == ip.VERSION and rec["params"]["diameter"] == 7
    assert rec["roi_stats"]["before"]["area_mm2"] == roi["w"] * roi["h"] * 0.25
    assert rec["roi_stats"]["std_ratio"] < 1          # 잡음 제거로 표준편차 감소


def _panel_app():
    import numpy as np
    import streamlit as st
    from ai.viewer_panel import show_processing_panel

    rng = np.random.default_rng(0)
    img = np.zeros((64, 64))
    yy, xx = np.mgrid[:64, :64]
    img[(yy - 32) ** 2 + (xx - 32) ** 2 < 24 ** 2] = 100
    img = img + rng.normal(0, 3, img.shape)
    labels = np.zeros((64, 64), int)
    labels[10:54, 10:54] = 3          # 피질
    labels[14:50, 14:50] = 2          # 백질
    labels[20:30, 20:30] = 17         # 해마 (100픽셀)
    st.session_state["record"] = show_processing_panel(img, key="t", pixel_spacing=[1, 1], label_slice=labels)


@pytest.mark.parametrize("algo", list(ip.PARAM_SPECS))
def test_panel_runs_every_algorithm(algo):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_panel_app).run()
    at.selectbox(key="t_algo").set_value(algo).run()
    assert not at.exception and not at.error
    rec = at.session_state["record"]
    assert rec["algorithm"] == algo and rec["params"] == ip.resolve_params(algo, None)


def test_panel_structure_roi_and_bad_rect():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_panel_app).run()
    at.radio(key="t_roi_mode").set_value("SynthSeg 구조").run()
    assert not at.exception and not at.error
    rec = at.session_state["record"]
    assert rec["roi"] == "hippocampus_left" and rec["roi_stats"]["before"]["n_pixels"] == 100

    at.radio(key="t_roi_mode").set_value("사각형 직접 지정").run()
    at.number_input(key="t_roi_x").set_value(60).run()   # 가로 12 → 영상 밖
    assert any("영상 밖" in e.value for e in at.error)
    assert at.session_state["record"] is None


def test_panel_otsu_uses_white_matter_when_labels_given():
    from streamlit.testing.v1 import AppTest

    def app():
        import numpy as np
        import streamlit as st
        from ai.viewer_panel import show_processing_panel

        rng = np.random.default_rng(1)
        img = 100 + rng.normal(0, 3, (40, 40))
        img[18:22, 25:29] = 200                      # 백질 안 밝은 점
        labels = np.zeros((40, 40), int)
        labels[:, :5] = 3                            # 피질
        labels[:, 5:35] = 2                          # 백질
        st.session_state["record"] = show_processing_panel(img, key="o", label_slice=labels)

    at = AppTest.from_function(app).run()
    at.selectbox(key="o_algo").set_value("otsu").run()
    assert not at.exception and not at.error
    assert any("백질" in c.value for c in at.caption)
    ex = at.session_state["record"]["extra"]
    assert ex["candidate_pixels"] == 16 and ex["region_pixels"] == 28 * 40   # 밝은 점만 후보
