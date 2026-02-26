import streamlit as st

from llm_extract import extract_runner_input
from model import load_model, predict_finish_seconds, ensure_model_local
from ml_utils import seconds_to_hms

st.set_page_config(page_title="Halfmarathon Time Estimator", page_icon="🏃‍♂️", layout="centered")

st.title("🏃‍♂️ Szacowanie czasu półmaratonu")
st.write("Wpisz krótką wiadomość: jak masz na imię, jaka jest Twoja płeć, wiek i czas na 5 km.")

with st.expander("Przykłady inputu"):
    st.code(
        "Cześć! Mam na imię Ola, jestem K, mam 34 lata, a moje 5 km to 00:28:10.\n"
        "Hej, Tomek (M), 41 lat, 5 km: 24:30"
    )

# Load model (and auto-download from Spaces if missing)
try:
    model = load_model()
    _, meta = ensure_model_local()
except Exception as e:
    st.error(
        "Nie mogę załadować modelu. Sprawdź konfigurację DigitalOcean Spaces (zmienne env) "
        "albo czy plik artifacts/model.joblib jest w repo.\n\n"
        f"Szczegóły: {e}"
    )
    st.stop()

if meta:
    st.caption(f"Model: MAE ≈ {meta.get('metrics', {}).get('mae_sec', 'n/a')} s | dane: {', '.join(meta.get('data_keys', []))}")

text = st.text_area("Twoja wiadomość", height=120, placeholder="Np. Jestem Marek, M, 38 lat, 5 km 00:26:40")

col1, col2 = st.columns([1, 1])
with col1:
    run = st.button("Oblicz", type="primary")
with col2:
    st.button("Wyczyść", on_click=lambda: st.session_state.update({"_clear": True}))

if st.session_state.get("_clear"):
    st.session_state["_clear"] = False
    st.rerun()

if run:
    if not text.strip():
        st.warning("Wpisz tekst 🙂")
        st.stop()

    data, missing, raw = extract_runner_input(text)

    if missing:
        st.warning("Brakuje danych: " + ", ".join(missing))
        st.info("Podaj je w tekście, np. `K, 34 lata, 5 km 00:28:10`.")
        if raw:
            st.caption("Debug (LLM): " + str(raw)[:300])
        st.stop()

    st.subheader("Zebrane dane")
    st.json(data)

    try:
        finish_sec = predict_finish_seconds(
            model,
            sex=data["sex"],
            age=int(data["age"]),
            time_5k=data["time_5k"],
        )
    except Exception as e:
        st.error(f"Nie udało się policzyć predykcji: {e}")
        st.stop()

    st.success(f"Szacowany czas półmaratonu: **{seconds_to_hms(int(finish_sec))}**")

    # trochę kontekstu
    st.caption("To przybliżenie na podstawie historycznych wyników i prostych cech.")
