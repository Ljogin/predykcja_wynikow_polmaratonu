import time
import streamlit as st

from llm_extract import extract_runner_input
from model import load_model, predict_finish_seconds, ensure_model_local
from ml_utils import seconds_to_hms, time_str_to_seconds

from langfuse import Langfuse

langfuse = Langfuse()
langfuse.auth_check()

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
    st.caption(
        f"Model: MAE ≈ {meta.get('metrics', {}).get('mae_sec', 'n/a')} s | "
        f"dane: {', '.join(meta.get('data_keys', []))}"
    )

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

    # 1 trace na kliknięcie
    with langfuse.start_as_current_span(
        name="halfmarathon_request",
        input={"text": text},
        metadata={
            "app": "halfmarathon-estimator",
            "model_created_at": meta.get("created_at") if meta else None,
            "sklearn_version": meta.get("sklearn_version") if meta else None,
            "numpy_version": meta.get("numpy_version") if meta else None,
            "data_keys": meta.get("data_keys") if meta else None,
        },
    ):
        # --- Extraction (LLM / parser) ---
        with langfuse.start_as_current_span(name="extract_runner_input"):
            data, missing, raw = extract_runner_input(text)
            langfuse.update_current_span(
                output={
                    "data": data,
                    "missing": missing,
                    "raw_present": bool(raw),
                }
            )

        # --- Validation + scores ---
        with langfuse.start_as_current_span(name="validate_input"):
            is_complete = 1.0 if (not missing) else 0.0
            langfuse.score_current_trace(
                name="input_complete",
                value=is_complete,
                comment=f"missing={missing}",
            )
            langfuse.score_current_trace(
                name="missing_fields_count",
                value=float(len(missing)),
            )

            if missing:
                st.warning("Brakuje danych: " + ", ".join(missing))
                st.info("Podaj je w tekście, np. `K, 34 lata, 5 km 00:28:10`.")
                if raw:
                    st.caption("Debug (LLM): " + str(raw)[:300])

                langfuse.update_current_trace(output={"status": "missing_fields", "missing": missing})
                langfuse.flush()
                st.stop()

            # dodatkowe score’y jakości danych (po zebraniu kompletnego inputu)
            # 1) format czasu
            t_ok = 1.0 if time_str_to_seconds(str(data.get("time_5k"))) is not None else 0.0
            langfuse.score_current_trace(
                name="time_format_ok",
                value=t_ok,
                comment=f"time_5k={data.get('time_5k')}",
            )

            # 2) płeć znormalizowana do M/F
            sex = str(data.get("sex", "")).upper().strip()
            sex_ok = 1.0 if sex in ("M", "F") else 0.0
            langfuse.score_current_trace(
                name="sex_normalized_ok",
                value=sex_ok,
                comment=f"sex={data.get('sex')}",
            )

        st.subheader("Zebrane dane")
        st.json(data)

        # --- Prediction ---
        try:
            t0 = time.time()
            with langfuse.start_as_current_span(
                name="predict_halfmarathon",
                input={
                    "sex": data["sex"],
                    "age": int(data["age"]),
                    "time_5k": data["time_5k"],
                },
            ):
                finish_sec = predict_finish_seconds(
                    model,
                    sex=data["sex"],
                    age=int(data["age"]),
                    time_5k=data["time_5k"],
                )
                latency_ms = (time.time() - t0) * 1000.0

                langfuse.update_current_span(
                    output={"finish_sec": float(finish_sec), "latency_ms": latency_ms}
                )
                langfuse.score_current_span(name="prediction_latency_ms", value=latency_ms)

        except Exception as e:
            st.error(f"Nie udało się policzyć predykcji: {e}")
            langfuse.update_current_trace(output={"status": "prediction_error", "error": str(e)})
            langfuse.flush()
            st.stop()

        st.success(f"Szacowany czas półmaratonu: **{seconds_to_hms(int(finish_sec))}**")
        st.caption("To przybliżenie na podstawie historycznych wyników i prostych cech.")

        # finalny output trace
        langfuse.update_current_trace(
            output={
                "status": "ok",
                "input": data,
                "finish_sec": float(finish_sec),
                "finish_hms": seconds_to_hms(int(finish_sec)),
            }
        )
        langfuse.flush()