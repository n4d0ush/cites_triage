"""Twee manieren om advertenties een risicoscore te geven.

1. Een regel-baseline, zoals een analist die met de hand zou opstellen.
2. Een logistische regressie op tekst en een paar kenmerken van verkoper en prijs.

Beide geven een score: hoe hoger, hoe eerder de advertentie bekeken moet worden.
"""

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

NUMERIEK = ["log_prijs", "log_accountleeftijd", "log_eerdere_advertenties"]


def volledige_tekst(df: pd.DataFrame) -> pd.Series:
    return (df["titel"] + ". " + df["tekst"]).str.lower()


def voeg_kenmerken_toe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["volledige_tekst"] = volledige_tekst(df)
    df["log_prijs"] = np.log1p(df["prijs_eur"])
    df["log_accountleeftijd"] = np.log1p(df["accountleeftijd_dagen"])
    df["log_eerdere_advertenties"] = np.log1p(df["eerdere_advertenties"])
    return df


# --- 1. Regel-baseline -------------------------------------------------------

def _baseline_termen():
    namen = []
    for s in C.SOORTEN:
        if s.beschermd:
            namen += [s.naam, *s.aliassen]       # spelvarianten kent de analist (nog) niet
    return [n.lower() for n in namen]


def _bevat(tekst: str, term: str) -> bool:
    return re.search(r"\b" + re.escape(term) + r"\b", tekst) is not None


def baseline_score(df: pd.DataFrame) -> np.ndarray:
    """Telt punten op, zoals een checklist.

    +2 als een beschermde soort of bekende bijnaam genoemd wordt
    +1 per rode vlag (bijv. 'zonder papieren')
    -1 per legaal signaal (bijv. 'CITES-certificaat aanwezig')
    +1 als het account jonger is dan 60 dagen
    """
    namen = _baseline_termen()
    vlaggen = [v.lower() for v in C.RODE_VLAGGEN]
    legaal = [v.lower() for v in C.LEGALE_SIGNALEN]
    scores = []
    for tekst, leeftijd in zip(volledige_tekst(df), df["accountleeftijd_dagen"]):
        s = 2.0 if any(_bevat(tekst, n) for n in namen) else 0.0
        s += sum(v in tekst for v in vlaggen)
        s -= sum(v in tekst for v in legaal)
        s += 1.0 if leeftijd < 60 else 0.0
        scores.append(s)
    return np.asarray(scores)


def checklist_kenmerken(df: pd.DataFrame) -> pd.DataFrame:
    """De onderdelen van de checklist als losse kolommen, plus prijs en verkoper."""
    namen = _baseline_termen()
    vlaggen = [v.lower() for v in C.RODE_VLAGGEN]
    legaal = [v.lower() for v in C.LEGALE_SIGNALEN]
    teksten = volledige_tekst(df)
    df = voeg_kenmerken_toe(df)
    return pd.DataFrame({
        "noemt_beschermde_soort": [float(any(_bevat(t, n) for n in namen)) for t in teksten],
        "rode_vlaggen": [float(sum(v in t for v in vlaggen)) for t in teksten],
        "legale_signalen": [float(sum(v in t for v in legaal)) for t in teksten],
        **{k: df[k].to_numpy() for k in NUMERIEK},
    }, index=df.index)


def train_checklist_model(train: pd.DataFrame) -> Pipeline:
    """Tweede baseline: dezelfde checklist, maar de gewichten worden geleerd in plaats van gekozen."""
    model = Pipeline([("schaal", StandardScaler()),
                      ("lr", LogisticRegression(class_weight="balanced", max_iter=2000))])
    model.fit(checklist_kenmerken(train), train["illegaal"].astype(int))
    return model


def checklist_model_score(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(checklist_kenmerken(df))[:, 1]


# --- 2. Logistische regressie op tekst -------------------------------------

def bouw_model(C_reg: float = 1.0) -> Pipeline:
    kenmerken = ColumnTransformer([
        # Lettergroepjes van 3-5 tekens: vangt ook verbasteringen als 'grijze roodstart'
        ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                    sublinear_tf=True, max_features=30000), "volledige_tekst"),
        # Losse woorden en woordparen
        ("woorden", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                    sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"), "volledige_tekst"),
        ("numeriek", StandardScaler(), NUMERIEK),
    ])
    return Pipeline([
        ("kenmerken", kenmerken),
        ("lr", LogisticRegression(C=C_reg, class_weight="balanced", max_iter=3000)),
    ])


def train_model(train: pd.DataFrame) -> Pipeline:
    train = voeg_kenmerken_toe(train)
    model = bouw_model()
    model.fit(train, train["illegaal"].astype(int))
    return model


def model_score(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(voeg_kenmerken_toe(df))[:, 1]
