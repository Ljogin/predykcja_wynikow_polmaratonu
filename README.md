# Halfmarathon Time Estimator (Streamlit + DigitalOcean)

Aplikacja szacuje czas ukończenia półmaratonu (21.0975 km) na podstawie:
- płci
- wieku
- czasu na 5 km

Projekt zawiera:
- `train_pipeline.ipynb` – notebook/pipeline do trenowania modelu (czytanie danych z DigitalOcean Spaces, czyszczenie, trening, zapis artefaktów lokalnie i do Spaces)
- `app.py` – aplikacja Streamlit, która przyjmuje tekst użytkownika i (z pomocą LLM + Langfuse) wyciąga dane wejściowe
- integrację z DigitalOcean Spaces przez S3 API (`boto3`)
- integrację z Langfuse do obserwowalności wywołań OpenAI

## 1) Wymagane zmienne środowiskowe

### DigitalOcean Spaces (S3)
- `DO_SPACES_KEY`
- `DO_SPACES_SECRET`
- `DO_SPACES_REGION` (np. `fra1`)
- `DO_SPACES_BUCKET` (nazwa bucketa/Space)
- `DO_SPACES_PREFIX` (opcjonalnie, np. `halfmarathon/`)

DigitalOcean pokazuje, że do Spaces używa się endpointu `${REGION}.digitaloceanspaces.com`. citeturn0search0

### OpenAI + Langfuse
- `OPENAI_API_KEY`
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_HOST` (np. `https://cloud.langfuse.com` albo Twój self-hosted)

Langfuse ma „drop-in replacement” dla OpenAI Python SDK. citeturn1search1turn1search5

## 2) Lokalny start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

## 3) Dane w Spaces

Wrzuć pliki CSV do Spaces, np. do:
- `data/halfmarathon_wroclaw_2023__final.csv`
- `data/halfmarathon_wroclaw_2024__final.csv`

(ścieżka jest konfigurowalna w `train_pipeline.ipynb`).

## 4) Trening modelu

Otwórz i uruchom `train_pipeline.ipynb` (albo uruchom `python train_pipeline.py`).

Artefakty:
- `artifacts/model.joblib`
- `artifacts/metadata.json`

Są zapisywane lokalnie i uploadowane do Spaces.

## 5) Deploy na DigitalOcean App Platform

Najprościej przez Dockerfile (App Platform automatycznie użyje Dockerfile jeśli jest w repo). citeturn0search12

Kroki:
1. Wrzuć projekt na GitHub/GitLab.
2. DigitalOcean → App Platform → Create App → podłącz repo.
3. Ustaw **Environment Variables** (te z sekcji 1).
4. Deploy.

Domyślny port Streamlit: 8501. Dockerfile wystawia 8501.

## Uwaga o LLM
Jeśli `OPENAI_API_KEY` nie jest ustawiony, aplikacja spróbuje prostego parsowania regex (mniej skuteczne).
