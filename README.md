# Student Performance Prediction - Backend

## Opis projekta

Ovaj repozitorij sadrži backend dio projekta Student Performance Prediction. Backend je napravljen u Flasku i služi za povezivanje modela strojnog učenja s frontend aplikacijom.

Projekt koristi dva modela:
- regresijski model koji predviđa rezultat ispita (`exam_score`)
- klasifikacijski model koji predviđa prolazak ispita (`pass/fail`)

Modeli su trenirani na datasetu Student Habits and Academic Performance s Kagglea.

---

## Pokretanje projekta

Projekt koristi Python 3.10.

### 1. Kreiranje virtualnog okruženja

```bash
python -m venv venv
```

Aktivacija:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

---

### 2. Instalacija ovisnosti

```bash
pip install -r requirements.txt
```

---

### 3. Pokretanje servera

```bash
python main.py
```

Backend radi na:
```
http://127.0.0.1:5005
```

---

## API endpointovi

| Endpoint | Opis |
|----------|------|
| `/api/overview` | osnovne informacije o datasetu |
| `/api/charts` | podaci za grafove |
| `/api/model_metrics` | metrike modela |
| `/api/predict` | predviđanje rezultata ispita |
| `/api/predict_pass` | predviđanje prolazak/pad |

---

## Notebook

Notebook `student.ipynb` sadrži:
- učitavanje i obradu podataka
- treniranje modela
- evaluaciju
- spremanje modela i artefakata

Pokretanje:

```bash
jupyter notebook student.ipynb
```

---

## Napomena

Frontend se nalazi u zasebnom repozitoriju https://github.com/KaatarinaGalic/student-performance-frontend i pokreće se odvojeno.
Prvo se pokreće backend, pa frontend.
