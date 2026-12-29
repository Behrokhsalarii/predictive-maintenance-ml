"""E1 / G1: data contract, provenance hash, label-mode consistency audit."""

from predictive_maintenance import config, data


def test_provenance_hash_matches(df_raw):
    assert data.sha256_of(data.raw_csv_path()) == config.DATA_PROVENANCE["sha256"]


def test_contract_validation(df_raw):
    checks = data.validate_contract(df_raw)
    assert checks["all_ok"]
    assert checks["shape"]["actual"] == (10000, 14)
    assert checks["missingness"]["total_missing"] == 0
    assert checks["udi"]["ok"]
    assert checks["product_id"]["ok"]
    assert checks["type_counts"]["observed"] == {"L": 6000, "M": 2997, "H": 1003}
    assert checks["ranges"]["ok"]
    assert checks["labels"]["ok"]


def test_contract_rejects_tampered_hash(tmp_path, df_raw):
    # A file whose hash is not the provenance-recorded one must be refused.
    bad = tmp_path / "ai4i2020.csv"
    bad.write_text("not the dataset")
    try:
        data.load_raw(bad)
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for tampered dataset")


def test_label_mode_consistency_audit(df_raw):
    audit = data.audit_label_mode_consistency(df_raw)
    assert audit["n_disagreements"] == 27
    assert audit["mode_positive_binary_negative"] == 18
    assert audit["binary_positive_mode_negative"] == 9
    # disposition is the frozen text used in README/report/model card
    assert audit["disposition"] == config.LABEL_DEFINITION
