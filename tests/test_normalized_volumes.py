from ai.inference import normalized_volumes


def test_normalized_volumes_percent_of_total():
    v = {"hippocampus_left": 4.0, "hippocampus_right": 4.0, "inf_ventricle_left": 1.0,
         "inf_ventricle_right": 0.5, "ventricle_left": 10.0, "ventricle_right": 10.0,
         "all_labels_total": 1000.0}
    r = normalized_volumes(v)
    assert r["hippocampus_total"] == 0.8 and r["hippocampus_left"] == 0.4
    assert r["inf_ventricle_total"] == 0.15 and r["ventricle_total"] == 2.0
    assert r["reference_ml"] == 1000.0


def test_normalized_volumes_missing_total_or_structure():
    assert normalized_volumes({"hippocampus_left": 4.0}) == {}
    r = normalized_volumes({"hippocampus_left": 4.0, "hippocampus_right": 4.0, "all_labels_total": 800.0})
    assert "ventricle_total" not in r and r["hippocampus_total"] == 1.0
