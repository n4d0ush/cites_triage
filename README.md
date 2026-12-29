# CITES-triage: welke advertenties bekijk je deze week eerst?

Een prototype dat online advertenties voor beschermde dieren en dierproducten een risicoscore geeft, zodat een team met beperkte capaciteit de meest verdachte advertenties als eerste bekijkt. Het model doet een voorstel en legt per advertentie uit waarom; een mens beslist.

**Alle data is nagebootst.** Er zitten geen echte advertenties, personen of NVWA-gegevens in. De cijfers laten zien hoe de methode werkt, niet hoe goed hij in de praktijk zou zijn.

![Capaciteitscurve](reports/capaciteitscurve.png)

## In het kort

- Het team kan per week 10 advertenties nader bekijken. Over oktober tot en met december (14 weken, 140 advertenties bekeken) vindt het tekstmodel 98 van de 121 illegale advertenties. Een vaste puntenregel vindt er 38 en willekeurig kiezen 11.
- **De eerlijke vergelijking is met de tweede baseline:** dezelfde checklist, maar met gewichten die uit de data geleerd worden. Die vindt er 78. Het grootste deel van de winst komt dus van het *leren van gewichten*. De tekst voegt daar nog ongeveer 15 tot 20 vondsten aan toe.
- Over 10 herhalingen met andere nagebootste data is het beeld stabiel: tekstmodel gemiddeld 100, checklist 85, vaste regel 45, toeval 13 (gemiddeld 147 illegale advertenties per testperiode). Het tekstmodel was in alle 10 runs beter dan de checklist, met 8 tot 23 vondsten verschil.
- **Gelijke behandeling:** de vaste regel selecteert legale advertenties van schrijvers met Nederlands als tweede taal (NT2) duidelijk vaker onterecht (gemiddeld 21% tegen 15%). Bij de geleerde modellen is het verschil kleiner, maar niet weg.

## Waarom dit project

De Inlichtingen- en Opsporingsdienst van de NVWA (NVWA-IOD) doet strafrechtelijk onderzoek naar onder meer fraude met beschermde vogels. In 2025 werden 520 vogels in beslag genomen en kwamen er ongeveer 150 fraudesignalen binnen ([jaarverslag NVWA-IOD 2025](https://zoek.officielebekendmakingen.nl/dossier/blg-1255200.pdf)). De vacature voor Data Scientist bij team Digicluster vraagt om prototypes die patronen vinden in onder meer tekst, met aandacht voor uitlegbaarheid, privacy en bias. Dit project is een kleine, eerlijke proeve daarvan.

## Begrippen

| Begrip | Betekenis |
| --- | --- |
| CITES | Internationaal verdrag dat de handel in bedreigde dier- en plantensoorten regelt. Voor veel soorten heb je papieren nodig om ze te mogen verhandelen. |
| NVWA-IOD | De opsporingsdienst (recherche) van de Nederlandse Voedsel- en Warenautoriteit. Een *bijzondere opsporingsdienst* (BOD) die werkt onder gezag van het Openbaar Ministerie. |
| Triage | Bepalen wat je als eerste bekijkt, omdat je niet alles kunt bekijken. |
| Capaciteit | Hoeveel advertenties het team per week kan bekijken. Hier: 10. |
| Baseline | Een simpele methode om mee te vergelijken. Als een ingewikkeld model niet beter is dan de baseline, heb je het niet nodig. |
| Precisie | Van wat je bekijkt: welk deel is echt illegaal? |
| Recall | Van alle illegale advertenties: welk deel vind je? |
| ROC-AUC / average precision | Maten voor hoe goed een score illegaal boven legaal rangschikt, los van de capaciteit. 1 is perfect. |
| Tijdsplits | Trainen op het verleden (januari t/m september), testen op de toekomst (oktober t/m december). Zo bootst je na hoe het model echt gebruikt wordt. |
| Leakage | Wanneer een model per ongeluk informatie gebruikt die het in het echt nog niet zou hebben, bijvoorbeeld uit de toekomst. Dan lijken de resultaten beter dan ze zijn. |
| Lettergroepjes (char n-grams) | Stukjes van 3 tot 5 tekens, zoals `roo`, `oods`. Daardoor herkent het model ook verbasteringen als "grijze roodstart". |
| Vals-positief | Een legale advertentie die toch geselecteerd wordt. Voor een eerlijke verkoper betekent dat onnodig onderzoek. |
| NT2 | Nederlands als tweede taal. In de simulatie schrijven deze verkopers met kleine taalfouten, los van of ze illegaal handelen. |
| AVG / Wpg | Algemene verordening gegevensbescherming en Wet politiegegevens. Voor opsporingsdiensten geldt bij strafrechtelijk werk de Wpg (via het Besluit politiegegevens bijzondere opsporingsdiensten). |

## Het probleem

Op online marktplaatsen worden dagelijks dieren aangeboden. De meeste advertenties zijn legaal (een grasparkiet, een gekweekte schildpad met papieren). Een klein deel is dat niet: wildvang, dieren zonder papieren, ivoor. Verkopers die illegaal handelen ontwijken zoekfilters met bijnamen, spelfouten en codewoorden. Een team kan per week maar een beperkt aantal advertenties uitzoeken. De vraag is dus niet "is deze advertentie illegaal?", maar **"welke 10 advertenties bekijk je deze week eerst?"**

## Aanpak

1. **Nagebootste data** (`simulatie.py`). 6.000 advertenties over 2025 van 1.800 verkopers, van wie 4% bewust illegaal handelt. Ongeveer 8,6% van de advertenties is illegaal. Om het niet te makkelijk te maken:
   - is een kwart van de illegale advertenties zo opgesteld dat ze er volledig legaal uitzien;
   - maken ook eerlijke verkopers soms tikfouten en gebruiken ze soms "snel weg" of "alleen contant";
   - duikt er vanaf november een nieuw codewoord op ("Zeldzaam exemplaar, meer info via DM"), dus ná de trainingsperiode;
   - schrijft 15% van de verkopers met kleine taalfouten (NT2), los van illegaliteit.
2. **Vier methodes** (`modellen.py`), allemaal met dezelfde capaciteit van 10 per week:
   - *Willekeurig*: de ondergrens.
   - *Regel-baseline*: punten zoals een analist ze met de hand zou kiezen: +2 voor een beschermde soort, +1 per rode vlag, -1 per legaal signaal, +1 voor een account jonger dan 60 dagen.
   - *Checklist met geleerde gewichten*: dezelfde onderdelen plus prijs en verkopersgeschiedenis, in een logistische regressie. De data bepaalt hoe zwaar elk onderdeel telt.
   - *Tekstmodel*: logistische regressie op losse woorden, woordparen, lettergroepjes en dezelfde cijfermatige kenmerken.
3. **Eerlijke evaluatie** (`analyse.py`): tijdsplits, per week de top 10 selecteren, tellen hoeveel daarvan illegaal is. De onzekerheid berekenen we door weken opnieuw te trekken (bootstrap). Het aantal eerdere advertenties van een verkoper telt alleen advertenties uit het verleden, om leakage te voorkomen.
4. **Uitleg per advertentie**: bij een lineair model is de bijdrage van een kenmerk *coëfficiënt × (waarde − gemiddelde in de trainingsdata)*. Dat is wat SHAP voor lineaire modellen berekent. Bijdragen van lettergroepjes tellen we op per woord, zodat je leesbare redenen ziet. Een test controleert dat alle bijdragen samen precies het verschil vormen tussen de score van de advertentie en die van een gemiddelde advertentie (op de interne logit-schaal van het model).
5. **Gelijke behandeling**: welk deel van de *legale* advertenties voor beschermde soorten wordt toch geselecteerd, per schrijfstijl?
6. **Robuustheid**: het hele experiment 10 keer herhalen met andere nagebootste data.

## Resultaten

Capaciteit 10 per week, oktober t/m december (seed 42, 121 illegale advertenties):

| Methode | Illegaal gevonden (van 140 bekeken) | Precisie | Recall | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- |
| Willekeurig | 11 | 8% | 9% | – | – |
| Regel-baseline | 38 | 27% | 31% | 0,74 | 0,26 |
| Checklist met geleerde gewichten | 78 | 56% | 64% | 0,93 | 0,68 |
| Tekstmodel | 98 | 70% | 81% | 0,97 | 0,86 |

Verschil tekstmodel min checklist: 20 vondsten (95%-interval 12 tot 27). Verschil tekstmodel min regel-baseline: 60 (47 tot 74).

Gemiddeld over 10 herhalingen met andere data (gemiddeld 147 illegale advertenties per testperiode):

| Methode | Gevonden (min–max) | Legale NT2-advertenties onterecht geselecteerd | Legale standaard-advertenties onterecht geselecteerd |
| --- | --- | --- | --- |
| Willekeurig | 13 (8–17) | 8,5% | 10,0% |
| Regel-baseline | 45 (31–52) | 20,7% | 14,6% |
| Checklist | 85 (64–95) | 10,2% | 7,5% |
| Tekstmodel | 100 (79–112) | 7,9% | 6,2% |

![Bias per schrijfstijl](reports/bias_schrijfstijl.png)

![Redenen van het model](reports/redenen_model.png)

### Wat ik hieruit opmaak

- **De stap van vaste punten naar geleerde gewichten levert het meest op** (gemiddeld +40 vondsten). De tekst levert daarbovenop gemiddeld +15. Dat is echt, want het was in elke run zo, maar het is kleiner dan de eerste stap. Als je een systeem zo simpel mogelijk wilt houden, is de checklist met geleerde gewichten een serieuze kandidaat.
- **Het model leunt zwaar op de verkoper**, vooral op het aantal eerdere advertenties en de leeftijd van het account (zie de figuur met redenen). Dat werkt in deze simulatie omdat malafide verkopers veel en vanaf nieuwe accounts adverteren. In het echt betekent dit ook dat een grote, eerlijke kweker eerder geselecteerd wordt. Bovendien zijn dit persoonsgegevens: zie Privacy.
- **Het nieuwe codewoord herkent het model níét.** Van de 26 advertenties met het codewoord in de testperiode selecteerde het tekstmodel er 21, maar via andere signalen: 65% bevatte ook een rode vlag, en de verkopers hadden vaak al veel eerdere advertenties geplaatst (mediaan 12, tegen 3 bij legale advertenties in dezelfde periode). Een verkoper die het codewoord gebruikt en verder alles netjes houdt, valt erdoorheen. Daarvoor zijn monitoring en regelmatig hertrainen met nieuwe, beoordeelde voorbeelden nodig.
- **De vaste regel benadeelt NT2-schrijvers.** Dat komt doordat de regel op exacte zinnen let. Wie "CTIES-certificaat aanwezig" of "eigen kwek" schrijft, krijgt de aftrek voor een legaal signaal niet. Bij legale advertenties voor beschermde soorten herkent de regel zo'n signaal in 66% van de standaard-advertenties, maar in maar 47% van de NT2-advertenties. Een kleine typfout zorgt dan voor een hogere score. De geleerde modellen hebben hier minder last van omdat ze ook op lettergroepjes letten, maar ook bij hen ligt het percentage voor NT2 gemiddeld iets hoger. Met ongeveer 90 legale NT2-advertenties per run is de schommeling groot (zie de zwarte strepen).

## Beperkingen

- **De data is nagebootst.** Ik heb zelf bepaald welke signalen bij illegale handel horen. Het model leert dus vooral de patronen terug die ik erin heb gestopt. Echte advertenties zijn rommeliger, meertalig en hebben foto's.
- **De labels zijn perfect.** In het echt weet je pas na onderzoek of iets illegaal was, en alleen voor de advertenties die je bekeken hebt. Dat geeft een vertekening (selectiebias): je leert van wat je eerder koos.
- **De status van soorten is vereenvoudigd.** Of een soort beschermd is en onder welke bijlage van CITES hij valt, moet je per soort controleren in [Species+](https://speciesplus.net) of bij RVO.
- **Geen beeld, audio of video.** Alleen tekst en een paar cijfers.
- **Logistische regressie is bewust simpel.** Een groter taalmodel kan beter scoren, maar is lastiger uit te leggen en te controleren.
- De eerste en laatste testweek zijn niet compleet (de periode begint op woensdag 1 oktober).

## Privacy en verantwoorde inzet

- **Persoonsgegevens.** Verkopersgeschiedenis en accountleeftijd zijn gegevens over personen. Bij strafrechtelijk werk van een bijzondere opsporingsdienst gelden de regels van de Wet politiegegevens, via het [Besluit politiegegevens bijzondere opsporingsdiensten](https://zoek.officielebekendmakingen.nl/stb-2019-475.pdf). Doelbinding, bewaartermijnen en wie welke score mag zien, moeten vooraf geregeld zijn.
- **Mens beslist.** De score bepaalt alleen de volgorde van bekijken. Een advertentie wordt nooit automatisch als illegaal aangemerkt.
- **AI-verordening.** AI die door rechtshandhavingsinstanties wordt ingezet kan onder de hoog-risicocategorie van de Europese AI-verordening vallen. Dat vraagt onder meer om risicobeheer, goede data, documentatie en menselijk toezicht. Of dit specifieke gebruik daaronder valt, is een juridische vraag die ik niet kan beantwoorden.
- **Bias meten is een vast onderdeel**, net als de capaciteitscurve. Niet eenmalig, maar bij elke hertraining.

## Volgende stappen

1. Testen op een kleine set echte, door rechercheurs beoordeelde advertenties, binnen de juridische kaders.
2. Een vaste evaluatie per maand: vindt het model nog evenveel, en duiken er nieuwe codewoorden op? Een analist kan nieuwe woorden toevoegen aan de checklist.
3. Bepalen of verkopersgegevens nodig en toegestaan zijn. Hoeveel verliest het model zonder? (Dat is één regel aanpassen in `NUMERIEK` in `modellen.py`.)
4. Beeldherkenning toevoegen: staat er een beschermde soort op de foto?
5. Een groter taalmodel vergelijken met deze baseline, alleen als het duidelijk beter is én uitlegbaar blijft.

## Projectstructuur

```text
cites-triage/
├── run_pipeline.py              # draait alles: data, training, evaluatie, figuren
├── requirements.txt
├── src/cites_triage/
│   ├── config.py                # alle aannames: soorten, kansen, capaciteit, data
│   ├── simulatie.py             # maakt de nagebootste advertenties
│   ├── modellen.py              # regel-baseline, checklist-model en tekstmodel
│   ├── analyse.py               # triage, capaciteitscurve, bootstrap, uitleg, bias
│   ├── robuustheid.py           # herhaalt alles met 10 andere seeds
│   └── figuren.py               # grafieken
├── app/dashboard.py             # Streamlit-dashboard met de triagelijst
├── tests/test_pipeline.py       # 9 tests met pytest
└── reports/                     # figuren, metrics.json en tabellen
```

De mappen `data/` en `models/` maakt de pipeline zelf aan. Ze staan niet in Git.

## Installatie en gebruik

Je hebt Python 3.11 of nieuwer nodig.

### Windows (Opdrachtprompt / cmd)

Gebruik de gewone Opdrachtprompt of de Anaconda Prompt, niet PowerShell.

```bat
cd pad\naar\cites-triage
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py
python -m pytest
streamlit run app\dashboard.py
```

Wil je toch PowerShell gebruiken, dan blokkeert die het activeren. Typ dan eerst `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### macOS / Linux

```bash
cd pad/naar/cites-triage
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py
python -m pytest
streamlit run app/dashboard.py
```

De pipeline duurt ongeveer een halve minuut. Het dashboard opent in je browser op `http://localhost:8501`.

## Hoe dit project is gemaakt

Dit project is gebouwd met hulp van generatieve AI (Claude, van Anthropic). De AI stelde de opzet voor en schreef het grootste deel van de code, de tests en deze README. Ik heb het project gedraaid, de code en resultaten gecontroleerd en doorgewerkt, en de keuzes in deze README nagelopen.

Een voorbeeld van die controle: de eerste versie van de simulatie was te makkelijk. Het model haalde een ROC-AUC van 0,995, omdat de nagebootste advertenties te duidelijke weggevers bevatten. Daarop is de simulatie realistischer gemaakt (verhulde illegale advertenties, tikfouten bij eerlijke verkopers, een codewoord dat pas na de trainingsperiode opduikt) en is de tweede baseline toegevoegd.

Ik vermeld dit omdat het gebruik van generatieve AI met aandacht voor uitlegbaarheid en controle precies is waar de vacature om vraagt, en omdat je moet kunnen zien wat van mij is en wat niet.
