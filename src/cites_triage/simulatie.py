"""Maakt een nagebootste dataset van online advertenties voor dieren en dierproducten.

Elke rij is één advertentie. De kolom `illegaal` is het (verzonnen) antwoord dat
het model moet leren voorspellen. In het echt ken je dat antwoord pas na onderzoek.
"""

import numpy as np
import pandas as pd

from . import config as C

_SOORTEN = {s.key: s for s in C.SOORTEN}


def _nt2_typos(tekst: str, rng: np.random.Generator) -> str:
    """Voegt kleine taalfouten toe, zoals iemand die Nederlands als tweede taal schrijft.

    Dit staat los van illegaliteit: het is een eigenschap van de schrijver.
    """
    woorden = tekst.split(" ")
    uit = []
    for w in woorden:
        if len(w) > 3 and rng.random() < 0.3:
            keuze = rng.integers(3)
            if keuze == 0:                       # twee letters omwisselen
                i = int(rng.integers(1, len(w) - 2))
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif keuze == 1:                     # dubbele klinker enkel maken
                for dubbel in ("aa", "ee", "oo", "uu"):
                    w = w.replace(dubbel, dubbel[0])
            else:                                # d aan het eind wordt t
                if w.endswith("d"):
                    w = w[:-1] + "t"
                elif w.endswith("d."):
                    w = w[:-2] + "t."
        uit.append(w)
    return " ".join(uit)


def _maak_verkopers(rng: np.random.Generator) -> pd.DataFrame:
    malafide = rng.random(C.N_VERKOPERS) < C.AANDEEL_MALAFIDE
    # Malafide accounts zijn meestal nieuw; bonafide verkopers zijn vaak al jaren actief
    leeftijd = np.where(
        malafide,
        rng.lognormal(np.log(45), 0.9, C.N_VERKOPERS),
        rng.lognormal(np.log(700), 0.9, C.N_VERKOPERS),
    )
    gewicht = np.where(malafide, C.ACTIVITEIT_MALAFIDE, 1.0)
    return pd.DataFrame({
        "verkoper_id": np.arange(C.N_VERKOPERS),
        "malafide": malafide,
        "accountleeftijd_start": leeftijd.round().astype(int) + 1,
        "gewicht": gewicht / gewicht.sum(),
    })


def _kies_soort(malafide: bool, rng: np.random.Generator) -> C.Soort:
    beschermd = [s for s in C.SOORTEN if s.beschermd]
    vrij = [s for s in C.SOORTEN if not s.beschermd]
    kans_beschermd = 0.8 if malafide else 0.45
    pool = beschermd if rng.random() < kans_beschermd else vrij
    return pool[int(rng.integers(len(pool)))]


def _schrijf_advertentie(soort, illegaal, datum, nt2, rng):
    """Bouwt titel en tekst uit zinnen. Geeft (titel, tekst, nieuw_codewoord) terug."""
    nieuw_codewoord = False
    zinnen = []

    verhuld = illegaal and rng.random() < C.KANS_VERHULD

    # 1. Hoe wordt de soort genoemd?
    if illegaal and not verhuld:
        if datum >= pd.Timestamp(C.NIEUW_CODEWOORD_VANAF) and rng.random() < C.KANS_NIEUW_CODEWOORD:
            naam = None                          # soortnaam wordt helemaal vermeden
            nieuw_codewoord = True
        elif rng.random() < 0.5 and soort.spelvarianten:
            naam = soort.spelvarianten[int(rng.integers(len(soort.spelvarianten)))]
        elif rng.random() < 0.5 and soort.aliassen:
            naam = soort.aliassen[int(rng.integers(len(soort.aliassen)))]
        else:
            naam = soort.naam
    else:
        if soort.spelvarianten and rng.random() < 0.05:      # ook eerlijke verkopers maken tikfouten
            naam = soort.spelvarianten[int(rng.integers(len(soort.spelvarianten)))]
        elif soort.aliassen and rng.random() < 0.15:
            naam = soort.aliassen[int(rng.integers(len(soort.aliassen)))]
        else:
            naam = soort.naam

    if naam is None:
        titel = "Zeldzaam dier te koop" if soort.groep != "product" else "Zeldzaam beeldje te koop"
        zinnen.append(C.CODEWOORD_ZIN)
    else:
        sjabloon = C.TITEL_SJABLONEN[int(rng.integers(len(C.TITEL_SJABLONEN)))]
        titel = sjabloon.format(naam=naam).capitalize()

    # 2. Rode vlaggen en signalen
    if illegaal and not verhuld:
        n_vlaggen = rng.binomial(3, 0.35)
        zinnen += list(rng.choice(C.RODE_VLAGGEN, size=n_vlaggen, replace=False))
        if rng.random() < 0.3:
            zinnen.append(C.VALSE_GERUSTSTELLING[int(rng.integers(len(C.VALSE_GERUSTSTELLING)))])
    else:
        # Legale advertenties, en verhulde illegale die een legale nadoen
        kans_signaal = 0.65 if soort.beschermd else 0.2
        if rng.random() < kans_signaal:
            zinnen.append(C.LEGALE_SIGNALEN[int(rng.integers(len(C.LEGALE_SIGNALEN)))])
        if rng.random() < 0.2:
            zinnen.append(C.MILDE_VLAGGEN[int(rng.integers(len(C.MILDE_VLAGGEN)))])

    # 3. Neutrale opvulling
    pool = C.NEUTRALE_ZINNEN_PRODUCT if soort.groep == "product" else C.NEUTRALE_ZINNEN
    zinnen += list(rng.choice(pool, size=int(rng.integers(2, 4)), replace=False))

    order = rng.permutation(len(zinnen))
    zinnen = [zinnen[i] for i in order]
    zinnen = [z if z.endswith(".") else z[0].upper() + z[1:] + "." for z in zinnen]
    tekst = " ".join(zinnen)

    if nt2:
        tekst = _nt2_typos(tekst, rng)
    return titel, tekst, nieuw_codewoord


def simuleer_advertenties(seed: int = C.SEED, n: int = C.N_ADVERTENTIES) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    verkopers = _maak_verkopers(rng)
    start = pd.Timestamp(C.START_DATUM)

    rijen = []
    verkoper_ids = rng.choice(verkopers.verkoper_id, size=n, p=verkopers.gewicht)
    dagen = rng.integers(0, C.N_DAGEN, size=n)
    for i in range(n):
        v = verkopers.iloc[verkoper_ids[i]]
        datum = start + pd.Timedelta(days=int(dagen[i]))
        soort = _kies_soort(bool(v.malafide), rng)
        if soort.beschermd:
            p = C.KANS_ILLEGAAL_MALAFIDE if v.malafide else C.KANS_ILLEGAAL_BONAFIDE
            illegaal = bool(rng.random() < p)
        else:
            illegaal = False
        nt2 = bool(rng.random() < C.AANDEEL_NT2)
        titel, tekst, nieuw = _schrijf_advertentie(soort, illegaal, datum, nt2, rng)
        prijsfactor = 0.6 if illegaal else 1.0        # illegale waar is vaak goedkoper
        prijs = soort.basisprijs * prijsfactor * rng.lognormal(0, 0.35)
        rijen.append({
            "datum": datum,
            "verkoper_id": int(v.verkoper_id),
            "accountleeftijd_dagen": int(v.accountleeftijd_start + dagen[i]),
            "soort_key": soort.key,
            "groep": soort.groep,
            "beschermd": soort.beschermd,
            "prijs_eur": round(float(prijs), 2),
            "titel": titel,
            "tekst": tekst,
            "schrijfstijl": "NT2" if nt2 else "standaard",
            "nieuw_codewoord": nieuw,
            "illegaal": illegaal,
        })

    df = pd.DataFrame(rijen).sort_values(["datum", "verkoper_id"]).reset_index(drop=True)
    df.insert(0, "advertentie_id", np.arange(len(df)))
    # Aantal eerdere advertenties van dezelfde verkoper. Alleen het verleden telt mee,
    # anders zou het model informatie uit de toekomst gebruiken (leakage).
    df["eerdere_advertenties"] = df.groupby("verkoper_id").cumcount()
    df["week"] = df["datum"].dt.to_period("W-SUN").dt.start_time
    return df


def tijdsplits(df: pd.DataFrame, test_vanaf: str = C.TEST_VANAF):
    grens = pd.Timestamp(test_vanaf)
    return df[df.datum < grens].copy(), df[df.datum >= grens].copy()
