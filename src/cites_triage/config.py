"""Alle aannames van het project op één plek.

Alles hier is verzonnen voor een simulatie. Niets komt uit echte NVWA-data.
Pas een getal aan, draai run_pipeline.py opnieuw en kijk wat er verandert.
"""

from dataclasses import dataclass, field

SEED = 42

# --- Simulatie -------------------------------------------------------------
N_ADVERTENTIES = 6000          # advertenties in één jaar
N_VERKOPERS = 1800
AANDEEL_MALAFIDE = 0.04        # deel van de verkopers dat bewust illegaal handelt
ACTIVITEIT_MALAFIDE = 5.0      # malafide verkopers plaatsen 5x zo vaak een advertentie
START_DATUM = "2025-01-01"
N_DAGEN = 365
AANDEEL_NT2 = 0.15             # advertenties geschreven door iemand met Nederlands als tweede taal

# Kans dat een advertentie voor een beschermde soort illegaal is
KANS_ILLEGAAL_BONAFIDE = 0.06
KANS_ILLEGAAL_MALAFIDE = 0.55

# Vanaf deze datum gebruiken illegale verkopers een nieuw codewoord (verschuiving in gedrag)
NIEUW_CODEWOORD_VANAF = "2025-11-01"   # na de trainingsperiode: het model heeft dit nooit gezien
KANS_NIEUW_CODEWOORD = 0.4

# Een deel van de illegale advertenties is zo opgesteld dat het er volledig legaal uitziet
KANS_VERHULD = 0.25
CODEWOORD_ZIN = "Zeldzaam exemplaar, meer info via DM."

# --- Evaluatie ------------------------------------------------------------
TEST_VANAF = "2025-10-01"      # trainen op jan-sep, testen op okt-dec (tijdsplits)
CAPACITEIT_PER_WEEK = 10       # zoveel advertenties kan het team per week nader bekijken
CAPACITEITEN_CURVE = [2, 4, 6, 8, 10, 15, 20, 30, 40]
N_BOOTSTRAP = 2000

DATA_DIR = "data"
REPORTS_DIR = "reports"
MODELS_DIR = "models"


@dataclass(frozen=True)
class Soort:
    key: str
    naam: str                    # Nederlandse naam zoals in een advertentie
    wetenschappelijk: str
    groep: str                   # vogel, reptiel, product
    beschermd: bool              # CITES-soort of beschermde inheemse soort
    basisprijs: float            # typische vraagprijs in euro
    aliassen: tuple = field(default_factory=tuple)      # bekende bijnamen (staan in de regel-baseline)
    spelvarianten: tuple = field(default_factory=tuple)  # verbasteringen om zoekfilters te ontwijken (niet in de baseline)


# Of een soort beschermd is, is hier vereenvoudigd. Controleer de status van echte
# soorten altijd in Species+ (speciesplus.net) of bij RVO.
SOORTEN = [
    # Beschermde vogels
    Soort("grijze_roodstaart", "grijze roodstaartpapegaai", "Psittacus erithacus", "vogel", True, 1500,
          ("grijze roodstaart", "roodstaart", "jaco"), ("grijze roodstart", "gr1jze roodstaart", "roodsteert")),
    Soort("blauwgele_ara", "blauwgele ara", "Ara ararauna", "vogel", True, 2500,
          ("blauw gele ara", "ara"), ("blauwgeele araa", "blauwgele arra")),
    Soort("geelkuifkaketoe", "geelkuifkaketoe", "Cacatua galerita", "vogel", True, 2000,
          ("kaketoe",), ("kakatoe", "geelkuif kakatoe")),
    Soort("amazone", "blauwvoorhoofdamazone", "Amazona aestiva", "vogel", True, 1200,
          ("amazone papegaai", "amazone"), ("amazoon", "blauwvoorhoofd amazoon")),
    Soort("distelvink", "distelvink", "Carduelis carduelis", "vogel", True, 60,
          ("putter", "puttertje"), ("distelvinkje wildvang", "putt3r")),
    # Niet-beschermde vogels (gangbare huisdieren)
    Soort("grasparkiet", "grasparkiet", "Melopsittacus undulatus", "vogel", False, 25),
    Soort("valkparkiet", "valkparkiet", "Nymphicus hollandicus", "vogel", False, 60),
    Soort("kanarie", "kanarie", "Serinus canaria", "vogel", False, 40),
    Soort("zebravink", "zebravink", "Taeniopygia guttata", "vogel", False, 15),
    Soort("agapornis", "perzikkopagapornis", "Agapornis roseicollis", "vogel", False, 50),
    # Beschermde reptielen
    Soort("griekse_landschildpad", "griekse landschildpad", "Testudo hermanni", "reptiel", True, 250,
          ("griekse schildpad", "hermanni"), ("grieks landschilpad", "hermani")),
    Soort("moorse_landschildpad", "moorse landschildpad", "Testudo graeca", "reptiel", True, 250,
          ("moorse schildpad", "graeca"), ("moors landschilpad", "greaca")),
    Soort("koningspython", "koningspython", "Python regius", "reptiel", True, 150,
          ("ball python", "royal python"), ("koningspyton", "bal python")),
    Soort("jemenkameleon", "jemenkameleon", "Chamaeleo calyptratus", "reptiel", True, 120,
          ("jemen kameleon",), ("jemen kamelion", "kamelion")),
    Soort("steppevaraan", "steppevaraan", "Varanus exanthematicus", "reptiel", True, 200,
          ("steppe varaan", "varaan"), ("stepe varan", "varan")),
    # Niet-beschermde reptielen
    Soort("baardagaam", "baardagaam", "Pogona vitticeps", "reptiel", False, 120),
    Soort("luipaardgekko", "luipaardgekko", "Eublepharis macularius", "reptiel", False, 60),
    Soort("korenslang", "korenslang", "Pantherophis guttatus", "reptiel", False, 70),
    # Beschermde producten
    Soort("ivoor", "ivoren beeldje", "Loxodonta africana", "product", True, 400,
          ("ivoor",), ("ivoorkleurig beeldje", "antiek been beeldje")),
    Soort("steenkoraal", "steenkoraal", "Scleractinia", "product", True, 80,
          ("koraal",), ("rifsteen", "levend steen")),
]

# Zinnen die op illegale handel kunnen wijzen (rode vlaggen)
RODE_VLAGGEN = [
    "zonder papieren", "alleen contant", "snel weg", "geen vragen",
    "direct uit import", "net binnen uit het buitenland", "geen adres, ophalen op afspraak", "wildvang",
]
# Milde rode vlaggen die ook in eerlijke advertenties voorkomen
MILDE_VLAGGEN = ["snel weg", "alleen contant", "ophalen op afspraak"]

# Zinnen die op legale handel wijzen
LEGALE_SIGNALEN = [
    "CITES-certificaat aanwezig", "met gesloten ring", "eigen kweek",
    "papieren en factuur aanwezig", "registratie aanwezig",
]
# Valse geruststelling in illegale advertenties
VALSE_GERUSTSTELLING = ["papieren volgen later", "papieren zijn onderweg"]

NEUTRALE_ZINNEN = [
    "Gezond en actief.", "Prijs is vast.", "Zie de foto's.", "Inclusief kooi of bak.",
    "Bezorgen kan in overleg.", "Wegens omstandigheden te koop.", "Rustig dier, went snel.",
    "Vragen? Stuur een bericht.", "Mooi exemplaar.", "Ophalen in het weekend kan ook.",
    "Meer info via DM.",
]

NEUTRALE_ZINNEN_PRODUCT = [
    "Mooi exemplaar.", "Prijs is vast.", "Zie de foto's.", "Uit een nalatenschap.",
    "Bezorgen kan in overleg.", "Vragen? Stuur een bericht.",
]

TITEL_SJABLONEN =["{naam} te koop", "Mooie {naam}", "{naam} aangeboden", "Prachtige {naam}"]
