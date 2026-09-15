# ASR sustavi

Ovaj repozitorij sadrži jednostavan sustav za prepoznavanje unaprijed
zadanog, zatvorenog skupa glasovnih naredbi na hrvatskom jeziku. Sustav se
trenira izravno na glasu jedne osobe — svaka
naredba (npr. "upali svjetlo", "koliko je sati") dobiva vlastiti skriveni
Markovljev model (HMM), treniran na nekoliko snimaka te osobe kako izgovara
baš tu frazu. Prepoznavanje nove snimke svodi se na pitanje koji od naučenih
modela najbolje objašnjava taj zvuk.

Akustične značajke temelje se na MFCC koeficijentima (Mel-Frequency Cepstral
Coefficients), a svaki model je Gaussov HMM (`hmmlearn.hmm.GaussianHMM`).

## Kako sustav radi

1. Korisnik snimi sebe kako izgovara svaku naredbu više puta.
2. Skripta pretvori te snimke u MFCC značajke i istrenira po jedan HMM za
   svaku naredbu.
3. Prilikom prepoznavanja nove snimke izračuna se koliko dobro (log-vjerojatnost)
   svaki naučeni model objašnjava tu snimku, a pobjeđuje model s najvišim
   scoreom.

## Preduvjeti i instalacija
Nakon kloniranja repozitorija potrebno je najprije pozicionirati se u njegov korijenski direktorij:

```bash
git clone https://github.com/lkurtovic/ASR-system.git
cd ASR-system
```

Zatim je potrebno postaviti virtualno okruženje i instalirati potrebne pakete:

```bash
python -m venv venv
source venv/bin/activate      # na Windowsu: venv\Scripts\activate
pip install librosa hmmlearn numpy scipy
```

## Upute za pokretanje

### 1. Snimanje podataka

Prvi korak je odabir naredbi koje sustav treba prepoznati (npr. "upali
svjetlo", "ugasi svjetlo", "koliko je sati", "pusti glazbu"). Za svaku
naredbu potrebno je snimiti njezin izgovor **10 puta**, konzistentnim
tempom i ritmom — nasumične pauze ili promjene brzine između ponavljanja
mogu rezultirati nestabilnim modelom.

Prije pokretanja skripte potrebno je ručno rasporediti snimke unutar
`dataset/` u podmape po rečenici (naziv mape bez
razmaka i dijakritika, riječi odvojene donjom crtom), primjerice:


```
dataset/
  upali_svjetlo/
    upali svjetlo1.wav
    upali svjetlo2.wav
    ...
    upali svjetlo10.wav
  ugasi_svjetlo/
    ugasi svjetlo1.wav
    ...
  koliko_je_sati/  
    koliko je sati1.wav
    ...
```

### 2. Organizacija snimaka u strukturu za treniranje

Skripta `preimenuj_snimke.py` prolazi kroz podmape `dataset/<rečenica>/` i
unutar svake preimenuje datoteke: prvih 7 (prema prirodnom redoslijedu) u
`train1.wav ... train7.wav`, a zadnje 3 u `test1.wav ... test3.wav`.
(Ova skripta je napravljena kako bi korisniku ubrzala proces dodavanja nove rečenice. 
Korisnik tako sada više ne mora ručno preimenovat svaku snimku zasebno u test1, test2, ...)

Zatim je potrebno pokrenuti:

```bash
python preimenuj_snimke.py
```

Rezultat će biti:

```
dataset/
  upali_svjetlo/
    test1.wav
    test2.wav
    test3.wav
    train1.wav
    ...
    train7.wav
  ugasi_svjetlo/
    test1.wav
    ...
  koliko_je_sati/  
    test1.wav
    ...
```


Ako neka podmapa ne sadrži točno 10 datoteka (7 za trening + 3 za test),
skripta je preskače i ispisuje upozorenje umjesto da nagađa raspored.

### 3. Treniranje i evaluacija

Skripta `treniraj_recenice.py` učitava sve `train*.wav` snimke iz svake
podmape unutar `dataset/`, trenira po jedan `GaussianHMM` za svaku naredbu
(broj stanja automatski se prilagođava broju riječi u naredbi) i odmah
evaluira točnost na `test*.wav` snimkama.

Pokretanje u terminalu:
```bash
python treniraj_recenice.py
```

Primjer ispisa:

```
Model treniran za rečenicu: 'upali_svjetlo' (n_components=10, 7 snimaka)
...
[OK ] Stvarna: upali_svjetlo        | Predikcija: upali_svjetlo
...
Točnost: 61.11% (11/18)
```

U dataset folderu se već nalazi 9 rečenica na kojima se može isprobati projekt.
Pokretanje u terminalu:
```bash
python treniraj_recenice.py
```

## Podešavanje

- **`STATES_PER_WORD`** (na vrhu datoteke `treniraj_recenice.py`) — broj
  stanja HMM-a po riječi u naredbi (zadana vrijednost: 5, ukupno ograničeno
  između 5 i 20 po naredbi). Dulje naredbe zahtijevaju više stanja da bi se
  obuhvatila njihova fonetska raznolikost, no prevelik broj stanja uz
  ograničenu količinu trening podataka može dovesti do nestabilnog
  treniranja (overfitting). Ako je postignuta točnost niska, preporučuje se
  eksperimentiranje s manjim (3-4) ili većim (6-7) vrijednostima.

## Struktura repozitorija

```
.
├── preimenuj_snimke.py        # organizira sirove snimke u strukturu za treniranje
├── treniraj_recenice.py       # trenira HMM po naredbi i evaluira točnost
│
└── dataset/                    # organizirane snimke po naredbi
```