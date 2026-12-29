<div align="center">

# 🌍 Beijing PM2.5 Air Quality Prediction

### Predviđanje koncentracije PM2.5 čestica primenom metoda mašinskog učenja

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-7651B5?style=for-the-badge)

![Dataset](https://img.shields.io/badge/Dataset-420%2C768%20records-9333EA?style=flat-square)
![Stations](https://img.shields.io/badge/Monitoring%20stations-12-0891B2?style=flat-square)
![Problem](https://img.shields.io/badge/Problem-Regression-16A34A?style=flat-square)
![Forecast](https://img.shields.io/badge/Forecast-1%20hour%20ahead-EA580C?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-22C55E?style=flat-square)

**Elektronski fakultet u Nišu**  
**Master akademske studije – Veštačka inteligencija i mašinsko učenje**

Predmet – Upravljanje i analiza velikih skupova podataka  
Projekat 1

**Autor – Dalibor Rajković**

</div>

---

## 📑 Sadržaj

- [Opis projekta](#opis-projekta)
- [Cilj istraživanja](#cilj-istrazivanja)
- [Skup podataka](#skup-podataka)
- [Opis atributa](#opis-atributa)
- [Metodologija rada](#metodologija)
- [Čišćenje podataka](#ciscenje)
- [Eksplorativna analiza podataka](#eda)
- [Feature Engineering](#feature-engineering)
- [Feature Selection](#feature-selection)
- [Vremenska podela podataka](#vremenska-podela)
- [Modeli mašinskog učenja](#modeli)
- [Evaluacija modela](#evaluacija)
- [Rezultati](#rezultati)
- [Analiza ekstremnog zagađenja](#ekstremi)
- [Primer predviđanja](#predikcija)
- [Zaključak](#zakljucak)
- [Pokretanje projekta](#pokretanje)
- [Literatura i izvori](#literatura)

---

<a id="opis-projekta"></a>

## 1. 🌍 Opis projekta

Zagađenje vazduha predstavlja jedan od značajnih ekoloških problema savremenih urbanih sredina. Posebnu pažnju posvećujemo suspendovanim česticama PM2.5, čiji aerodinamički prečnik iznosi do 2,5 mikrometara.

Koncentracija ovih čestica zavisi od velikog broja međusobno povezanih faktora, među kojima se izdvajaju meteorološki uslovi, izvori emisija, geografski položaj i prethodno stanje atmosfere.

U okviru ovog projekta analiziramo podatke o kvalitetu vazduha prikupljene sa 12 mernih stanica na teritoriji Pekinga i razvijamo modele mašinskog učenja za predviđanje koncentracije PM2.5 jedan sat unapred.

Projekat obuhvata kompletan postupak obrade podataka, od učitavanja i integracije izvornih datoteka do treniranja, optimizacije, evaluacije i interpretacije regresionih modela.

| Karakteristika | Opis |
|---|---|
| Oblast | Machine Learning, Data Science |
| Tip problema | Regresija |
| Tip učenja | Nadgledano mašinsko učenje |
| Vrsta podataka | Prostorno-vremenski podaci |
| Ciljna promenljiva | PM2.5(t + 1) |
| Horizont prognoze | Jedan sat unapred |
| Broj mernih stanica | 12 |
| Broj izvornih zapisa | 420.768 |
| Broj izvornih atributa | 18 |
| Vremenska rezolucija | Jedan sat |
| Period posmatranja | 01.03.2013. – 28.02.2017. |
| Programsko okruženje | Python, Jupyter Notebook |

---

<a id="cilj-istrazivanja"></a>

## 2. 🎯 Cilj istraživanja

Osnovni cilj projekta jeste razvoj regresionog modela koji na osnovu trenutno dostupnih meteoroloških parametara, vremenskih i prostornih karakteristika i prethodnih merenja može da predvidi koncentraciju PM2.5 čestica u narednom satu.

Matematički, problem možemo predstaviti kao

$$
\widehat{y}_{s,t+1} = f(\mathbf{X}_{s,t})
$$

gde su

- $\widehat{y}_{s,t+1}$ – predviđena koncentracija PM2.5 na stanici $s$ u narednom satu.
- $\mathbf{X}_{s,t}$ – skup ulaznih karakteristika dostupnih u trenutku $t$.
- $f$ – funkcija koju model mašinskog učenja određuje tokom obučavanja.

### Istraživačka pitanja

- Koliko meteorološki parametri utiču na kvalitet prognoze?
- Koliki je značaj brzine i smera vetra?
- Koliko trenutno merenje PM2.5 doprinosi predviđanju naredne vrednosti?
- Da li prethodna merenja i pokretni proseci poboljšavaju rezultate?
- Da li podaci sa susednih mernih stanica povećavaju preciznost prognoze?
- Da li je efikasnije predviđati koncentraciju ili njenu promenu?
- Koliko uspešno modeli predviđaju ekstremno visoke koncentracije?

---

<a id="skup-podataka"></a>

## 3. 📊 Skup podataka

Za realizaciju projekta koristimo **Beijing Multi-Site Air Quality Dataset**, dostupan u okviru repozitorijuma UCI Machine Learning Repository.

🔗 [Beijing Multi-Site Air Quality Dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)

Skup podataka sastoji se od 12 CSV datoteka, pri čemu svaka datoteka sadrži satna merenja jedne merne stanice tokom četiri godine.

### Merne stanice

| Redni broj | Merna stanica | Geografska širina | Geografska dužina |
|---:|---|---:|---:|
| 1 | Aotizhongxin | 39.982 | 116.397 |
| 2 | Changping | 40.217 | 116.230 |
| 3 | Dingling | 40.292 | 116.220 |
| 4 | Dongsi | 39.929 | 116.417 |
| 5 | Guanyuan | 39.929 | 116.339 |
| 6 | Gucheng | 39.914 | 116.184 |
| 7 | Huairou | 40.328 | 116.628 |
| 8 | Nongzhanguan | 39.937 | 116.461 |
| 9 | Shunyi | 40.127 | 116.655 |
| 10 | Tiantan | 39.886 | 116.407 |
| 11 | Wanliu | 39.987 | 116.287 |
| 12 | Wanshouxigong | 39.878 | 116.352 |

Svaka merna stanica sadrži 35.064 vremenska zapisa.

Ukupan broj zapisa nakon integracije iznosi

$$
12 \times 35.064 = 420.768
$$

Geografske koordinate preuzimamo iz dodatnog naučnog izvora i koristimo ih za izradu mapa, određivanje rastojanja između stanica i formiranje prostornih karakteristika.

---

<a id="opis-atributa"></a>

## 4. 📋 Opis atributa

| Atribut | Značenje | Merna jedinica |
|---|---|---|
| `No` | Redni broj zapisa | – |
| `year` | Godina merenja | – |
| `month` | Mesec merenja | – |
| `day` | Dan u mesecu | – |
| `hour` | Sat merenja | h |
| `PM2.5` | Koncentracija finih suspendovanih čestica | µg/m³ |
| `PM10` | Koncentracija suspendovanih čestica PM10 | µg/m³ |
| `SO2` | Koncentracija sumpor-dioksida | µg/m³ |
| `NO2` | Koncentracija azot-dioksida | µg/m³ |
| `CO` | Koncentracija ugljen-monoksida | µg/m³ |
| `O3` | Koncentracija ozona | µg/m³ |
| `TEMP` | Temperatura vazduha | °C |
| `PRES` | Atmosferski pritisak | hPa |
| `DEWP` | Temperatura tačke rose | °C |
| `RAIN` | Količina padavina | mm |
| `wd` | Smer vetra | – |
| `WSPM` | Brzina vetra | m/s |
| `station` | Naziv merne stanice | – |

Tokom obrade podataka formiramo dodatne karakteristike koje opisuju vremensku zavisnost, prethodna merenja i prostorne odnose između stanica.

---

<a id="metodologija"></a>

## 5. ⚙️ Metodologija rada

Realizaciju projekta organizujemo kroz devet međusobno povezanih faza.

| Faza | Naziv | Opis |
|:---:|---|---|
| 01 | Učitavanje podataka | Uvoz biblioteka, učitavanje CSV datoteka i prikaz mernih stanica |
| 02 | Integracija podataka | Objedinjavanje svih tabela u jedinstveni DataFrame |
| 03 | Čišćenje podataka | Analiza nedostajućih vrednosti, duplikata i fizičke ispravnosti |
| 04 | Eksplorativna analiza | Statistička analiza i vizuelizacija zavisnosti |
| 05 | Feature Engineering | Formiranje vremenskih, kategorijskih i prostornih karakteristika |
| 06 | Feature Selection | Eksperimentalno poređenje različitih grupa ulaza |
| 07 | Vremenska podela | Hronološka podela podataka za obuku, validaciju i testiranje |
| 08 | Treniranje modela | Obučavanje i optimizacija regresionih modela |
| 09 | Evaluacija | Poređenje rezultata, analiza grešaka i pojedinačne prognoze |

### Tok obrade podataka

```mermaid
flowchart TD
    A[12 CSV datoteka] --> B[Integracija podataka]
    B --> C[Čišćenje podataka]
    C --> D[Eksplorativna analiza]
    D --> E[Feature Engineering]
    E --> F[Feature Selection]
    F --> G[Vremenska podela]
    G --> H[Obuka i validacija]
    H --> I[Poređenje modela]
    I --> J[Prognoza PM2.5 za naredni sat]

    style A fill:#6d28d9,color:#ffffff
    style E fill:#7c3aed,color:#ffffff
    style H fill:#0891b2,color:#ffffff
    style J fill:#059669,color:#ffffff
```

---

<a id="ciscenje"></a>

## 6. 🧹 Čišćenje podataka

Pre statističke analize i treniranja modela proveravamo kvalitet prikupljenih podataka.

Posebnu pažnju posvećujemo očuvanju vremenskog kontinuiteta, jer uklanjanje nepotpunih redova pre formiranja vremenskih karakteristika može dovesti do pogrešnog povezivanja merenja.

### 6.1. Analiza nedostajućih vrednosti

Nedostajuće vrednosti mogu nastati usled prekida rada senzora, održavanja mernih uređaja, problema u komunikaciji ili grešaka prilikom prikupljanja podataka.

| Atribut | Broj nedostajućih vrednosti | Procenat |
|---|---:|---:|
| PM2.5 | 8.739 | 2,08% |
| PM10 | 6.449 | 1,53% |
| SO2 | 9.021 | 2,14% |
| NO2 | 12.116 | 2,88% |
| CO | 20.701 | 4,92% |
| O3 | 13.277 | 3,16% |
| TEMP | 398 | 0,09% |
| PRES | 393 | 0,09% |
| DEWP | 403 | 0,10% |
| RAIN | 390 | 0,09% |
| wd | 1.822 | 0,43% |
| WSPM | 318 | 0,08% |

Ukupno identifikujemo **74.027 nedostajućih vrednosti**, što predstavlja približno 0,98% svih polja izvorne tabele.

### 6.2. Obrada nedostajućih vrednosti

Prilikom obrade primenjujemo sledeće postupke.

- Zadržavamo vremenske zapise sa nedostajućim merenjima tokom formiranja vremenskih karakteristika.
- Nepoznatom smeru vetra dodeljujemo posebnu kategoriju `NA`.
- Za pojedinačne statističke analize koristimo dostupne parove merenja.
- Iz zajedničkog skupa za modeliranje izdvajamo redove sa poznatom ciljnom vrednošću i potrebnim lokalnim ulazima.
- Nedostajuće vrednosti susednih merenja zadržavamo kod HGB modela koji podržava takve podatke.

### 6.3. Uklanjanje duplikata

Prilikom provere duplikata iz poređenja izostavljamo atribut `No`, jer predstavlja redni broj zapisa unutar izvorne datoteke.

Dva identična merenja mogu imati različite redne brojeve, zbog čega bi uključivanje ovog atributa moglo da spreči njihovo prepoznavanje.

Dodatno proveravamo jedinstvenost kombinacije merne stanice i vremenske oznake.

### 6.4. Provera fizičke opravdanosti

Proveravamo da li postoje negativne koncentracije zagađivača, negativne količine padavina, negativne brzine vetra i nepozitivne vrednosti atmosferskog pritiska.

### Rezultati obrade

| Pokazatelj | Vrednost |
|---|---:|
| Početni broj zapisa | 420.768 |
| Broj potvrđenih duplikata | 0 |
| Broj zapisa za modeliranje | 388.676 |
| Broj izostavljenih zapisa | 32.092 |
| Udeo zadržanih zapisa | 92,37% |

---

<a id="eda"></a>

## 7. 📈 Eksplorativna analiza podataka (EDA)

Eksplorativnu analizu koristimo za razumevanje raspodele podataka, identifikovanje obrazaca i obrazlaganje izbora ulaznih karakteristika.

Analizu sprovodimo na razvojnom periodu od marta 2013. do kraja februara 2015. godine.

U okviru ove faze analiziramo

- raspodelu koncentracije PM2.5,
- vremenske promene koncentracije,
- povezanost sa brzinom i smerom vetra,
- povezanost sa temperaturom vazduha,
- povezanost sa atmosferskim pritiskom,
- povezanost sa temperaturom tačke rose,
- povezanost sa količinom padavina,
- dnevne, mesečne i sezonske promene,
- Pearsonovu i Spearmanovu korelaciju,
- autokorelaciju vremenskih nizova.

### 7.1. Zavisnost koncentracije PM2.5 od brzine vetra

| Brzina vetra | Srednja vrednost PM2.5 | Medijana PM2.5 |
|---|---:|---:|
| 0–1 m/s | 101,77 | 80,00 |
| 1–2 m/s | 90,69 | 70,00 |
| 2–3 m/s | 66,75 | 45,00 |
| 3–4 m/s | 46,86 | 23,00 |
| 4–5 m/s | 34,10 | 16,00 |
| 5–6 m/s | 30,58 | 15,00 |
| ≥ 6 m/s | 30,58 | 15,00 |

Sve koncentracije izražene su u µg/m³. Intervali brzine uključuju donju, a isključuju gornju granicu.

Uočavamo izraženo smanjenje medijane koncentracije PM2.5 sa porastom brzine vetra.

Pri brzinama manjim od 1 m/s medijana iznosi 80 µg/m³, dok pri brzinama od 3 do 4 m/s iznosi 23 µg/m³.

Ovakav obrazac saglasan je sa fizičkim procesima disperzije i transporta suspendovanih čestica u atmosferi.

### 7.2. Zavisnost koncentracije PM2.5 od padavina

| Količina padavina | Broj merenja | Medijana PM2.5 | Srednja vrednost PM2.5 |
|---|---:|---:|---:|
| Bez kiše | 199.018 | 61,00 | 84,25 |
| Do 1 mm | 4.653 | 72,00 | 78,78 |
| Preko 1 do 5 mm | 1.653 | 54,00 | 66,16 |
| Preko 5 mm | 494 | 84,50 | 97,45 |

Iako padavine mogu doprineti uklanjanju suspendovanih čestica iz atmosfere, u posmatranim podacima ne dobijamo monotono smanjenje koncentracije sa povećanjem količine padavina.

Na rezultate mogu uticati sezonski uslovi, prethodno stanje atmosfere, trajanje padavina i velika razlika u broju merenja između grupa.

Zbog toga povezanost meteoroloških veličina dodatno proveravamo kroz modele mašinskog učenja.

---

<a id="feature-engineering"></a>

## 8. 🛠️ Feature Engineering

Tokom ove faze formiramo dodatne ulazne karakteristike kojima predstavljamo vremensku i prostornu zavisnost podataka.

### 8.1. Formiranje ciljne promenljive

Ciljnu promenljivu formiramo pomeranjem koncentracije PM2.5 za jedan sat unapred, nezavisno za svaku mernu stanicu.

```python
rad["cilj"] = rad.groupby("station")["PM2.5"].shift(-1)
```

| Vreme | Trenutni PM2.5 | Ciljna vrednost |
|---|---:|---:|
| 12:00 | 40 | 45 |
| 13:00 | 45 | 52 |
| 14:00 | 52 | 60 |
| 15:00 | 60 | 55 |

*Ilustrativni primer formiranja ciljne promenljive.*

### 8.2. Kodiranje kategorijskih promenljivih

Za kodiranje naziva mernih stanica i smerova vetra koristimo One-Hot Encoding.

Na ovaj način kategorijske promenljive predstavljamo skupom binarnih indikatora.

```python
indikatori = pd.get_dummies(kat, dtype="int8")
```

### 8.3. Ciklično kodiranje vremena

Sat i mesec predstavljamo pomoću sinusnih i kosinusnih funkcija kako bismo očuvali njihovu periodičnost.

Za sat koristimo

$$
hour_{sin} = \sin\left(\frac{2\pi h}{24}\right)
$$

$$
hour_{cos} = \cos\left(\frac{2\pi h}{24}\right)
$$

Analogno kodiramo mesece koristeći period od 12 meseci.

Na ovaj način modelu omogućavamo da prepozna vremensku bliskost između 23 h i 00 h, odnosno između decembra i januara.

### 8.4. Lag karakteristike

Lag karakteristike koristimo za uključivanje prethodno izmerenih koncentracija PM2.5.

| Karakteristika | Značenje |
|---|---|
| `PM2.5` | Trenutna koncentracija |
| `lag_1` | Koncentracija pre jednog sata |
| `lag_3` | Koncentracija pre tri sata |
| `lag_24` | Koncentracija pre 24 sata |

### 8.5. Rolling karakteristike

Pokretne proseke koristimo za opisivanje kretanja koncentracije tokom prethodnih vremenskih intervala.

| Karakteristika | Značenje |
|---|---|
| `prosek_3` | Prosečna koncentracija prethodna tri sata |
| `prosek_6` | Prosečna koncentracija prethodnih šest sati |

Pokretni prosek računamo prema izrazu

$$
RollingMean_k(t)=\frac{1}{k}\sum_{i=1}^{k}PM2.5(t-i)
$$

Trenutnu koncentraciju koristimo kao zasebnu ulaznu karakteristiku.

### 8.6. Prostorne karakteristike

Za određivanje najbliže merne stanice koristimo Haversine formulu, kojom izračunavamo približno rastojanje između dve tačke na površini Zemlje.

Formiramo dve dodatne karakteristike.

| Karakteristika | Značenje |
|---|---|
| `sused_lag1` | Koncentracija PM2.5 na najbližoj stanici u prethodnom satu |
| `razlika_lag1` | Razlika koncentracija susedne i lokalne stanice u prethodnom satu |

Na primer, najbliža stanica lokaciji Dongsi jeste Nongzhanguan, udaljena približno 3,86 km.

Ako je na stanici Dongsi prethodno izmereno 23 µg/m³, a na susednoj stanici 11 µg/m³, prostorna razlika iznosi

$$
\Delta PM2.5 = 11-23=-12\ \mu g/m^3
$$

Ovim postupkom ispitujemo da li merenja sa drugih lokacija mogu doprineti kvalitetu lokalne prognoze.

---

<a id="feature-selection"></a>

## 9. 🔍 Feature Selection

Izbor ulaznih karakteristika realizujemo eksperimentalnim poređenjem različitih grupa ulaza.

Za početno poređenje koristimo regresiono stablo sa istim hiperparametrima i istim vremenskim intervalima obučavanja i provere.

| Grupa | Ulazne karakteristike | Broj ulaza | MAE |
|:---:|---|---:|---:|
| A | Meteorologija bez vetra, kalendar i stanica | 20 | 33,066 |
| B | Grupa A i karakteristike vetra | 38 | 33,284 |
| C | Grupa B i trenutni PM2.5 | 39 | 9,010 |
| D | Grupa C, lag i rolling karakteristike | 44 | 8,796 |
| E | Grupa D bez karakteristika vetra | 26 | **8,793** |

Najveće poboljšanje ostvarujemo uključivanjem trenutne koncentracije PM2.5.

Uključivanjem prethodnih merenja i pokretnih proseka dodatno smanjujemo srednju apsolutnu grešku.

Mala razlika između grupa D i E predstavlja razlog za dodatno ispitivanje doprinosa vetra primenom drugih algoritama.

### Konačne grupe ulaza

| Grupa | Broj karakteristika |
|---|---:|
| Osnovni skup bez vetra | 26 |
| Prošireni skup sa vetrom | 44 |
| Prošireni skup sa vetrom i susednom stanicom | 46 |

---

<a id="vremenska-podela"></a>

## 10. ⏳ Vremenska podela podataka

Pošto analiziramo vremenske nizove, podatke delimo hronološkim redosledom.

Nasumična podela mogla bi da dovede do situacije u kojoj model tokom obučavanja koristi podatke iz budućih vremenskih perioda za predviđanje ranijih vrednosti.

Kako bismo sprečili curenje podataka (*Data Leakage*), podelu realizujemo prema vremenu ciljnog merenja.

| Period | Namena | Broj primera |
|---|---|---:|
| Mart 2013. – februar 2015. | Obuka za izbor karakteristika | 196.568 |
| Mart 2015. – avgust 2015. | Provera grupa ulaza | 48.661 |
| Septembar 2015. – februar 2016. | Validacija i optimizacija | 47.970 |
| Mart 2016. – februar 2017. | Završno testiranje | 95.477 |

### Konačna podela

| Skup | Broj primera |
|---|---:|
| Trening skup nakon ponovne obuke | 293.199 |
| Test skup | 95.477 |
| **Ukupno** | **388.676** |

Za definisanje vremenskog validacionog perioda koristimo `PredefinedSplit` iz biblioteke Scikit-learn.

---

<a id="modeli"></a>

## 11. 🤖 Modeli mašinskog učenja

U okviru projekta implementiramo tri algoritma mašinskog učenja i referentni model postojanosti.

### 11.1. Persistence Model – Baseline

Referentni model zasniva se na pretpostavci da će koncentracija u narednom satu biti jednaka poslednjoj izmerenoj koncentraciji.

$$
\widehat{PM2.5}(t+1)=PM2.5(t)
$$

Ovaj model koristimo za procenu stvarnog doprinosa algoritama mašinskog učenja.

### 11.2. Decision Tree Regressor

Stablo odlučivanja koristi niz uslova nad ulaznim karakteristikama i postepeno deli skup podataka na manje podskupove.

Konačnu predikciju određujemo na osnovu vrednosti ciljne promenljive u odgovarajućem završnom čvoru.

### 11.3. Random Forest Regressor

Slučajna šuma predstavlja ansambl većeg broja stabala odlučivanja.

Konačnu prognozu dobijamo usrednjavanjem pojedinačnih predikcija stabala.

$$
\widehat{y}=\frac{1}{N}\sum_{i=1}^{N}T_i(X)
$$

Posebno ispitujemo dve varijante slučajne šume.

- Random Forest bez karakteristika vetra.
- Random Forest sa brzinom i smerom vetra.

### 11.4. HistGradientBoostingRegressor

HistGradientBoostingRegressor predstavlja algoritam gradijentnog pojačavanja stabala koji uzastopnim dodavanjem novih stabala poboljšava prethodnu procenu modela.

Ispitujemo tri različita pristupa.

| Model | Način predviđanja |
|---|---|
| HGB nivo | Direktno predviđanje koncentracije PM2.5 |
| HGB promena | Predviđanje promene koncentracije |
| HGB sused | Predviđanje promene uz prostorne karakteristike |

Za predviđanje promene koristimo ciljnu veličinu

$$
\Delta y(t)=y(t+1)-y(t)
$$

Konačnu prognozu koncentracije dobijamo pomoću izraza

$$
\widehat{y}(t+1)=\max(0,y(t)+\widehat{\Delta y}(t))
$$

Donjom granicom od nula sprečavamo pojavu fizički nemogućih negativnih koncentracija.

### 11.5. Optimizacija hiperparametara

Za optimizaciju stabla odlučivanja i slučajne šume koristimo `GridSearchCV`.

| Hiperparametar | Decision Tree | Random Forest |
|---|---:|---:|
| `max_depth` | 12 | 12 |
| `min_samples_leaf` | 60 | 5 |
| `n_estimators` | – | 48 |
| `max_samples` | – | 0.20 |
| `max_features` | – | 0.60 |
| `random_state` | 42 | 42 |

Za HGB modele koristimo unapred definisane zajedničke hiperparametre.

```python
HistGradientBoostingRegressor(
    loss="absolute_error",
    max_iter=100,
    early_stopping=False,
    random_state=42
)
```

---

<a id="evaluacija"></a>

## 12. 📐 Evaluacija modela

Za procenu kvaliteta regresionih modela koristimo tri osnovne metrike.

### MAE – Mean Absolute Error

Srednja apsolutna greška predstavlja prosečno apsolutno odstupanje predviđenih vrednosti od stvarnih merenja.

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\widehat{y}_i|
$$

Manja vrednost MAE označava bolje rezultate modela.

### RMSE – Root Mean Squared Error

Koren srednje kvadratne greške daje veću težinu velikim odstupanjima.

$$
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\widehat{y}_i)^2}
$$

### R² – Coefficient of Determination

Koeficijent determinacije koristimo za procenu kvaliteta modela u odnosu na varijabilnost stvarnih vrednosti.

$$
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\widehat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\overline{y})^2}
$$

Za MAE i RMSE poželjne su manje vrednosti, dok je za R² poželjna vrednost što bliža jedinici.

---

<a id="rezultati"></a>

## 13. 🏆 Rezultati modela

Sve modele ocenjujemo na istih **95.477 testnih primera**.

### 13.1. Poređenje performansi

| Model | MAE validacija ↓ | MAE test ↓ | RMSE ↓ | R² ↑ | Smanjenje MAE u odnosu na Baseline |
|---|---:|---:|---:|---:|---:|
| Persistence | 10,5466 | 10,1472 | 19,4652 | 0,9456 | 0,00% |
| Decision Tree | 10,9542 | 10,0791 | 18,8621 | 0,9490 | 0,67% |
| Random Forest bez vetra | 10,3981 | 9,6385 | 18,2943 | 0,9520 | 5,01% |
| Random Forest sa vetrom | 10,2244 | 9,5211 | **18,0162** | **0,9534** | 6,17% |
| HGB nivo | 10,8778 | 9,5958 | 18,7619 | 0,9495 | 5,43% |
| HGB promena | 9,7750 | 9,3940 | 18,2023 | 0,9525 | 7,42% |
| **HGB sused** | **9,7346** | **9,3808** | 18,1955 | 0,9525 | **7,55%** |

MAE i RMSE izraženi su u µg/m³.

### 13.2. Izbor najboljeg modela

Kao primarni kriterijum za izbor modela koristimo najmanju srednju apsolutnu grešku na validacionom skupu.

Prema ovom kriterijumu najbolji rezultat ostvaruje **HistGradientBoostingRegressor sa prostornim karakteristikama i predviđanjem promene koncentracije**.

<div align="center">

| Pokazatelj | Ostvareni rezultat |
|---|---:|
| 🥇 Najmanji MAE | **9,3808 µg/m³** |
| RMSE izabranog modela | 18,1955 µg/m³ |
| R² izabranog modela | 0,9525 |
| Poboljšanje u odnosu na Baseline | **7,55%** |
| Broj ulaznih karakteristika | 46 |
| Broj testnih primera | 95.477 |

</div>

Random Forest sa karakteristikama vetra ostvaruje najmanji RMSE i najveći koeficijent determinacije na završnom testu.

Razlika u rezultatima pokazuje značaj izbora odgovarajuće metrike u skladu sa ciljem primene modela.

### 13.3. Doprinos karakteristika vetra

Za dodatnu proveru značaja vetra upoređujemo dve slučajne šume sa identičnim hiperparametrima.

| Mesec | MAE bez vetra | MAE sa vetrom | Smanjenje MAE |
|---|---:|---:|---:|
| Septembar 2015. | 6,436 | 6,360 | 0,076 |
| Oktobar 2015. | 8,280 | 8,161 | 0,119 |
| Novembar 2015. | 11,711 | 11,551 | 0,159 |
| Decembar 2015. | 17,520 | 17,193 | 0,327 |
| Januar 2016. | 9,522 | 9,404 | 0,117 |
| Februar 2016. | 8,699 | 8,457 | 0,242 |

Uključivanjem brzine i smera vetra ostvarujemo smanjenje greške u svih šest meseci validacionog perioda.

### 13.4. Važnost ulaznih karakteristika

Za interpretaciju modela koristimo permutacionu važnost (*Permutation Importance*).

Postupak se zasniva na promeni redosleda vrednosti pojedinih karakteristika i ponovnom izračunavanju greške već obučenog modela.

| Grupa karakteristika | Porast MAE nakon permutacije |
|---|---:|
| Trenutni PM2.5 | 71,7194 |
| Istorija koncentracije | 1,6375 |
| Brzina i smer vetra | 0,6799 |
| Vremenske karakteristike | 0,5788 |
| Ostali meteorološki parametri | 0,4577 |
| Susedna merna stanica | 0,1419 |
| Oznaka merne stanice | 0,0364 |

Rezultati su dobijeni na uzorku od 2.000 testnih primera uz tri ponavljanja permutacije.

Najveći značaj ima trenutna koncentracija PM2.5, koju izabrani model koristi i kao ulaznu karakteristiku i kao osnovu za izračunavanje buduće koncentracije.

### 13.5. Doprinos prostornih karakteristika

Uključivanjem podataka sa najbliže merne stanice ostvarujemo

- smanjenje MAE na 8 od 12 mernih stanica,
- smanjenje MAE u 10 od 12 testnih meseci,
- prosečno smanjenje MAE od 0,0132 µg/m³,
- relativno poboljšanje od približno 0,14%.

Rezultati ukazuju na mali dodatni doprinos prostornih karakteristika u posmatranom eksperimentu.

---

<a id="ekstremi"></a>

## 14. 🚨 Analiza ekstremnog zagađenja

Posebnu pažnju posvećujemo kvalitetu predviđanja tokom perioda izrazito visokog zagađenja vazduha.

Za potrebe eksperimenta usvajamo analitički prag

$$
PM2.5 > 150\ \mu g/m^3
$$

Od ukupno 95.477 testnih primera, čak 13.666 pripada ovoj grupi, što predstavlja 14,31% testnog skupa.

### 14.1. Greške pri visokim koncentracijama

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Persistence | 20,498 | 33,567 | 0,858 |
| Decision Tree | 21,607 | 34,202 | 0,852 |
| Random Forest bez vetra | 20,106 | 32,809 | 0,864 |
| Random Forest sa vetrom | 19,924 | 32,673 | 0,865 |
| HGB nivo | 21,101 | 35,255 | 0,843 |
| HGB promena | 19,521 | 32,506 | 0,867 |
| **HGB sused** | **19,488** | **32,505** | **0,867** |

### 14.2. Predviđanje novih prekoračenja praga

Posebno analiziramo situacije u kojima je trenutna koncentracija manja ili jednaka 150 µg/m³, dok u narednom satu prelazi ovu vrednost.

U testnom skupu identifikujemo ukupno **1.203 nova prelaska praga**.

| Model | Uspešne najave | Propušteni prelasci | Lažni alarmi | Odziv | Preciznost |
|---|---:|---:|---:|---:|---:|
| Persistence | 0 | 1.203 | 0 | 0,00% | – |
| Decision Tree | 209 | 994 | 213 | 17,37% | 49,53% |
| Random Forest bez vetra | 122 | 1.081 | 86 | 10,14% | 58,65% |
| Random Forest sa vetrom | 143 | 1.060 | 104 | 11,89% | 57,89% |
| HGB nivo | 199 | 1.004 | 154 | 16,54% | 56,37% |
| HGB promena | **220** | **983** | 165 | **18,29%** | 57,14% |
| HGB sused | 214 | 989 | 156 | 17,79% | 57,84% |

Ovaj deo istraživanja pokazuje da visok koeficijent determinacije i mala prosečna greška ne garantuju uspešno predviđanje naglih promena koncentracije.

Za razvoj sistema ranog upozoravanja potrebno je dodatno ispitati modele specijalizovane za prepoznavanje prekoračenja praga.

---

<a id="predikcija"></a>

## 15. 🔮 Primer predviđanja za zadate parametre

U okviru projekta implementiramo funkciju koja omogućava formiranje ulaznih karakteristika na osnovu ručno zadatih meteoroloških parametara i istorijskih merenja.

### Ulazni parametri

Koristimo poslednja dostupna merenja sa stanice Dongsi.

| Parametar | Vrednost |
|---|---|
| Merna stanica | Dongsi |
| Datum | 28.02.2017. |
| Vreme | 23:00 |
| Temperatura | 8,6 °C |
| Atmosferski pritisak | 1014,1 hPa |
| Temperatura tačke rose | −15,9 °C |
| Padavine | 0 mm |
| Smer vetra | NNE |
| Brzina vetra | 1,3 m/s |
| Trenutni PM2.5 | 30 µg/m³ |
| Prethodnih šest merenja | 12, 13, 16, 18, 23, 23 |
| PM2.5 pre 24 sata | 65 µg/m³ |
| PM2.5 susedne stanice pre jednog sata | 11 µg/m³ |

### Primer Python koda

Nakon izvršavanja ćelija za pripremu podataka i obučavanje modela, pojedinačnu prognozu možemo dobiti na sledeći način.

```python
novi_unos = pripremi_unos(
    stanica="Dongsi",
    vreme="2017-02-28 23:00",
    temp=8.6,
    pritisak=1014.1,
    rosa=-15.9,
    kisa=0,
    smer="NNE",
    brzina=1.3,
    sada=30,
    prethodnih_6=[12, 13, 16, 18, 23, 23],
    pre_24=65,
    sused_pre_1=11
)

procena = predvidi(novi_unos).clip(lower=0).iloc[0]

print(procena.round(2))
```

### Dobijene prognoze

| Model | Predviđeni PM2.5 (µg/m³) |
|---|---:|
| Persistence | 30,00 |
| Decision Tree | 30,90 |
| Random Forest bez vetra | 30,68 |
| Random Forest sa vetrom | 30,96 |
| HGB nivo | 29,22 |
| HGB promena | 27,99 |
| **HGB sused** | **28,63** |

> Za stanicu Dongsi izabrani model predviđa koncentraciju PM2.5 od **28,63 µg/m³** za 1. mart 2017. godine u 00:00.

Stvarno merenje za ovaj termin nije dostupno u izvornom skupu podataka, zbog čega pojedinačnu grešku ove prognoze nije moguće odrediti.

### Uticaj promene brzine vetra na predikciju

Zadržavamo sve ostale ulazne parametre i menjamo samo brzinu vetra.

| Brzina vetra | RF bez vetra | RF sa vetrom | HGB promena | HGB sused |
|---|---:|---:|---:|---:|
| 0,5 m/s | 30,68 | 30,85 | 29,59 | 29,25 |
| 1,3 m/s | 30,68 | 30,96 | 27,99 | 28,63 |
| 3,0 m/s | 30,68 | 30,22 | 26,21 | 26,52 |
| 5,0 m/s | 30,68 | 30,01 | 25,84 | 26,59 |

Ovim eksperimentom analiziramo osetljivost obučenih modela na promenu jedne ulazne karakteristike.

Dobijene vrednosti predstavljaju reakciju modela na zadate parametre i ne predstavljaju dokaz fizičke uzročnosti.

---

<a id="zakljucak"></a>

## 16. 📝 Zaključak

U okviru ovog projekta analizirali smo 420.768 satnih zapisa prikupljenih sa 12 mernih stanica na teritoriji Pekinga tokom četvorogodišnjeg perioda.

Nakon integracije, čišćenja podataka i formiranja dodatnih karakteristika, za obučavanje i evaluaciju modela izdvojili smo 388.676 odgovarajućih primera.

Rezultati istraživanja ukazuju na izraženu vremensku zavisnost koncentracije PM2.5. Najveći doprinos kvalitetu jednočasovne prognoze ostvarili smo uključivanjem trenutne koncentracije, dok su prethodna merenja i pokretni proseci omogućili dodatno smanjenje greške.

Eksplorativnom analizom utvrdili smo izraženu povezanost koncentracije PM2.5 sa brzinom vetra. Doprinos meteoroloških karakteristika prognoziranju dodatno smo potvrdili poređenjem slučajnih šuma sa vetrom i bez vetra, pri čemu smo u svih šest meseci validacionog perioda ostvarili smanjenje srednje apsolutne greške.

Najbolji rezultat prema primarnom kriterijumu MAE ostvarili smo primenom algoritma HistGradientBoostingRegressor, predviđanjem promene koncentracije i uključivanjem podataka sa najbliže merne stanice.

| Ključni rezultat | Vrednost |
|---|---:|
| Najbolji model prema MAE | HGB sused |
| MAE | **9,3808 µg/m³** |
| RMSE | **18,1955 µg/m³** |
| R² | **0,9525** |
| Smanjenje MAE u odnosu na Baseline | **7,55%** |
| Najmanji RMSE među svim modelima | **18,0162 µg/m³** |
| Najveći R² među svim modelima | **0,9534** |

Posebno značajan rezultat predstavlja činjenica da je predviđanje promene koncentracije ostvarilo manju srednju apsolutnu grešku od direktnog predviđanja buduće koncentracije pomoću istog algoritma.

Uključivanje prostornih karakteristika dovelo je do dodatnog, relativno malog poboljšanja rezultata.

Analizom ekstremnih koncentracija utvrdili smo da modeli imaju poteškoća pri predviđanju naglih porasta zagađenja. Ovaj rezultat ukazuje na potrebu za dodatnim istraživanjem metoda namenjenih ranom upozoravanju na epizode visokog zagađenja.

### Ograničenja istraživanja

- Prognoza obuhvata vremenski horizont od jednog sata.
- Modeli su evaluirani na poznatim mernim stanicama.
- Za većinu modela potrebna su dostupna lokalna merenja PM2.5.
- Nedostaju detaljni podaci o lokalnim izvorima emisija.
- Završna godina korišćena je i u ranijoj verziji projekta, pa proširene eksperimente treba dodatno potvrditi na novim vremenskim periodima.

### Mogućnosti daljeg unapređenja

- Implementacija XGBoost, LightGBM i CatBoost algoritama.
- Primena LSTM i GRU neuronskih mreža.
- Prognoziranje za 3, 6, 12 i 24 sata unapred.
- Razvoj rezervnog modela za slučaj prekida rada senzora.
- Uključivanje prostornih karakteristika zasnovanih na smeru vetra.
- Primena vremenske unakrsne validacije.
- Razvoj sistema za rano upozoravanje na ekstremno zagađenje.
- Izrada interaktivne aplikacije za predviđanje kvaliteta vazduha.

---

## 17. 💻 Korišćene tehnologije

| Tehnologija | Namena |
|---|---|
| Python | Implementacija postupaka obrade i modeliranja |
| Pandas | Učitavanje, integracija i obrada podataka |
| NumPy | Numerički proračuni i ciklično kodiranje |
| Matplotlib | Vizuelizacija podataka |
| Seaborn | Statistička vizuelizacija |
| Scikit-learn | Implementacija, optimizacija i evaluacija modela |
| Leaflet | Interaktivna geografska mapa |
| GeoJSON | Čuvanje geografskih granica |
| Jupyter Notebook | Dokumentovanje i izvršavanje projekta |
| Visual Studio Code | Razvojno okruženje |

---

<a id="pokretanje"></a>

## 18. 🚀 Pokretanje projekta

### Struktura repozitorijuma

| Datoteka ili direktorijum | Opis |
|---|---|
| `README.md` | Dokumentacija projekta |
| `Beijing_PM25_Projekat_1_9_faza_Final.ipynb` | Kompletna Jupyter sveska |
| `Beijing_PM25_Pregled.html` | HTML prikaz kompletnog projekta |
| `Mapa_Pekinga.html` | Interaktivna mapa mernih stanica |
| `data/` | Izvorne CSV datoteke i geografski podaci |
| `data/peking.geojson` | Administrativna granica Pekinga |
| `requirements.txt` | Potrebne Python biblioteke |
| `Uputstvo.txt` | Uputstvo za pokretanje |
| `Leaflet-LICENSE.txt` | Licenca biblioteke Leaflet |

### 18.1. Kreiranje virtuelnog okruženja

Za realizaciju projekta korišćen je Python 3.12.

```bash
python -m venv .venv
```

Aktivacija okruženja na Linux-u i macOS-u.

```bash
source .venv/bin/activate
```

Aktivacija okruženja na Windows-u kroz PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

### 18.2. Instalacija biblioteka

```bash
python -m pip install -r requirements.txt
```

### 18.3. Pokretanje JupyterLab okruženja

```bash
python -m pip install jupyterlab
python -m jupyter lab
```

Nakon pokretanja otvaramo datoteku

[Beijing_PM25_Projekat_1_9_faza_Final.ipynb](./Beijing_PM25_Projekat_1_9_faza_Final.ipynb)

Ćelije izvršavamo redom pomoću opcije **Run All**.

Projekat možemo pokrenuti i u Visual Studio Code okruženju uz instalirane Python i Jupyter dodatke.

### 18.4. Pregled bez izvršavanja koda

Za pregled kompletnog projekta sa sačuvanim rezultatima, tabelama i grafikonima preuzimamo i otvaramo HTML datoteke u internet pregledaču.

- 📓 [Jupyter Notebook](./Beijing_PM25_Projekat_1_9_faza_Final.ipynb)
- 📊 [HTML pregled projekta](./Beijing_PM25_Pregled.html)
- 🗺️ [Interaktivna mapa Pekinga](./Mapa_Pekinga.html)

Osnovni prikaz interaktivne mape dostupan je bez internet veze. Za opcionu uličnu podlogu OpenStreetMap potrebna je internet konekcija.

---

<a id="literatura"></a>

## 19. 📚 Literatura i izvori

1. Chen, S. (2017). *Beijing Multi-Site Air Quality*. UCI Machine Learning Repository.  
   https://doi.org/10.24432/C5RK5G

2. Foreback et al. (2022). *Supplementary material – Table S1*. Atmospheric Chemistry and Physics.  
   https://doi.org/10.5194/acp-22-11089-2022-supplement

3. Runfola et al. (2020). *geoBoundaries – A global database of political administrative boundaries*.  
   https://doi.org/10.1371/journal.pone.0231866

4. [Scikit-learn Documentation](https://scikit-learn.org/stable/)

5. [Pandas Documentation](https://pandas.pydata.org/docs/)

6. [NumPy Documentation](https://numpy.org/doc/)

7. [Matplotlib Documentation](https://matplotlib.org/stable/)

8. [Seaborn Documentation](https://seaborn.pydata.org/)

9. [Leaflet Documentation](https://leafletjs.com/)

10. [OpenStreetMap](https://www.openstreetmap.org/copyright)

### Licenca skupa podataka

Izvorni skup podataka dostupan je pod licencom [Creative Commons Attribution 4.0 International – CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

<div align="center">

### 👨‍💻 Autor

**Dalibor Rajković**

Elektronski fakultet u Nišu  
Master akademske studije  
Veštačka inteligencija i mašinsko učenje

---

**Beijing PM2.5 Air Quality Prediction**

*Data Science • Machine Learning • Environmental Data Analysis*

</div>
