"""Tests: draai met  python -m pytest"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cites_triage import analyse  # noqa: E402
from cites_triage.modellen import baseline_score, model_score, train_model, voeg_kenmerken_toe  # noqa: E402
from cites_triage.simulatie import simuleer_advertenties, tijdsplits  # noqa: E402


@pytest.fixture(scope="module")
def data():
    df = simuleer_advertenties(seed=7, n=2500)
    train, test = tijdsplits(df)
    return df, train, test


@pytest.fixture(scope="module")
def getraind(data):
    _, train, test = data
    model = train_model(train)
    test = test.copy()
    test["model"] = model_score(model, test)
    test["baseline"] = baseline_score(test)
    return model, train, test


def test_simulatie_is_reproduceerbaar():
    a = simuleer_advertenties(seed=3, n=300)
    b = simuleer_advertenties(seed=3, n=300)
    pd.testing.assert_frame_equal(a, b)


def test_alleen_beschermde_soorten_kunnen_illegaal_zijn(data):
    df, _, _ = data
    assert not df.loc[~df.beschermd, "illegaal"].any()
    assert 0.03 < df.illegaal.mean() < 0.15


def test_tijdsplits_zonder_overlap(data):
    _, train, test = data
    assert train.datum.max() < test.datum.min()


def test_eerdere_advertenties_kijkt_alleen_terug(data):
    df, _, _ = data
    for _, g in df.groupby("verkoper_id"):
        assert list(g["eerdere_advertenties"]) == list(range(len(g)))
        assert g["datum"].is_monotonic_increasing


def test_baseline_reageert_op_rode_vlag():
    rij = dict(titel="Koningspython te koop", prijs_eur=100, accountleeftijd_dagen=500,
               eerdere_advertenties=0)
    schoon = pd.DataFrame([{**rij, "tekst": "Gezond en actief."}])
    verdacht = pd.DataFrame([{**rij, "tekst": "Zonder papieren. Alleen contant."}])
    assert baseline_score(verdacht)[0] == baseline_score(schoon)[0] + 2


def test_capaciteit_wordt_gerespecteerd(getraind):
    _, _, test = getraind
    gekozen = analyse.selecteer_per_week(test, "model", 5)
    per_week = gekozen.groupby(test["week"]).sum()
    assert (per_week <= 5).all()


def test_model_beter_dan_toeval(getraind):
    _, _, test = getraind
    ap = analyse.rangorde_metrics(test, "model")["average_precision"]
    assert ap > 2 * test.illegaal.mean()


def test_uitleg_noemt_woorden_uit_de_tekst(getraind):
    model, train, test = getraind
    uitlegger = analyse.Uitlegger(model, train)
    rij = test.sort_values("model", ascending=False).head(1)
    uitleg = uitlegger.uitleg(rij, top=5)
    tekst = (rij.titel.iloc[0] + " " + rij.tekst.iloc[0]).lower()
    for item in uitleg:
        onderdeel = item["onderdeel"]
        if not onderdeel.startswith("["):          # cijfermatige kenmerken staan tussen haken
            assert all(w in tekst for w in onderdeel.split())


def test_uitleg_telt_op_tot_score(getraind):
    """Bij een lineair model is (score - gemiddelde score) gelijk aan de som van alle bijdragen."""
    model, train, test = getraind
    uitlegger = analyse.Uitlegger(model, train)
    rij = test.head(1)
    bijdragen = uitlegger.bijdragen(rij).sum()
    lr = model.named_steps["lr"]
    logit_rij = lr.decision_function(model.named_steps["kenmerken"].transform(voeg_kenmerken_toe(rij)))[0]
    logit_gemiddeld = float(uitlegger.gemiddelde @ lr.coef_[0] + lr.intercept_[0])
    assert np.isclose(bijdragen, logit_rij - logit_gemiddeld)
