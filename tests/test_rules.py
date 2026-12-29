"""E2 / G2: documented simulator rules must reproduce the mode flags exactly."""

from predictive_maintenance import config, rules
from predictive_maintenance.features import FeatureEngineer


def test_deterministic_rules_exact(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
    df_feat = fe.fit_transform(df_raw)
    audit = rules.audit_rules(df_raw, df_feat)
    for mode in ("HDF", "PWF", "OSF"):
        r = audit["per_mode"][mode]
        assert r["TP"] == int((df_raw[mode] == 1).sum())
        assert r["FP"] == 0
        assert r["FN"] == 0
        assert r["agreement_pct"] == 100.0


def test_rule_binary_has_no_false_positives(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
    df_feat = fe.fit_transform(df_raw)
    audit = rules.audit_rules(df_raw, df_feat)
    rb = audit["per_mode"]["rule_binary"]
    assert rb["FP"] == 0
    assert rb["TP"] == 287
    assert rb["FN"] == 52  # TWF (stochastic) + RNF (random) residuals


def test_irreducible_ceiling_quantified(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
    df_feat = fe.fit_transform(df_raw)
    audit = rules.audit_rules(df_raw, df_feat)
    twf = audit["irreducible_ceiling"]["TWF"]
    assert twf["records_wear_ge_200"] == 801
    assert twf["TWF_fires_among_them"] == 45
    assert twf["firing_rate_at_threshold"] == round(45 / 801, 4)
    assert audit["irreducible_ceiling"]["RNF"]["records"] == 19


def test_rule_classifier_binary_deterministic(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET).fit(df_raw)
    pred = rules.rule_classifier_binary(fe.transform(df_raw))
    assert set(pred) == {0, 1}
    assert len(pred) == len(df_raw)
