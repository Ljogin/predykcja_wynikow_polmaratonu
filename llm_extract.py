import os
import re
from typing import Any, Dict, Tuple, Optional

from pydantic import BaseModel, Field, ValidationError

from ml_utils import time_str_to_seconds

# Langfuse drop-in replacement for OpenAI Python SDK
# See: https://langfuse.com/integrations/model-providers/openai-py citeturn1search1
try:
    from langfuse.openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # fallback


class RunnerInput(BaseModel):
    name: str = Field(..., description="Imię/nick użytkownika")
    sex: str = Field(..., description="M albo F")
    age: int = Field(..., ge=10, le=90)
    time_5k: str = Field(..., description="czas na 5 km w formacie HH:MM:SS (np. 00:25:30)")


def _regex_fallback(text: str) -> Tuple[Optional[Dict[str, Any]], list[str]]:
    """
    Very simple fallback parser when OpenAI key isn't available.
    Accepts patterns like:
      - "mam na imię Ola, K, 34 lata, 5km 00:28:10"
      - "name: Tomek, sex M, age 41, 5k 24:30" (MM:SS also supported)
    """
    missing = []
    name = None
    sex = None
    age = None
    t = None

    # name
    m = re.search(r"(?:mam na imię|nazywam się|imi[eę]\s*[:=])\s*([A-Za-zĄąĆćĘęŁłŃńÓóŚśŹźŻż\- ]+)", text, re.I)
    if m:
        name = m.group(1).strip().split()[0]

    # sex
    m = re.search(r"\b([MKF])\b", text.upper())
    if m:
        sex = "M" if m.group(1) == "M" else "F"

    # age
    m = re.search(r"(\d{1,2})\s*(?:lat|l)\b", text, re.I)
    if m:
        age = int(m.group(1))
    else:
        m = re.search(r"\bage\s*[:=]\s*(\d{1,2})\b", text, re.I)
        if m:
            age = int(m.group(1))

    # time 5k (HH:MM:SS or MM:SS)
    m = re.search(r"(\d{1,2}:\d{2}:\d{2})", text)
    if m:
        t = m.group(1)
    else:
        m = re.search(r"\b(\d{1,2}:\d{2})\b", text)
        if m:
            mm, ss = m.group(1).split(":")
            t = f"00:{int(mm):02d}:{int(ss):02d}"

    if not name: missing.append("imie")
    if not sex: missing.append("plec (M/K)")
    if age is None: missing.append("wiek")
    if not t: missing.append("czas 5 km (HH:MM:SS albo MM:SS)")

    if missing:
        return None, missing

    return {"name": name, "sex": sex, "age": age, "time_5k": t}, []


def extract_runner_input(text: str) -> Tuple[Optional[Dict[str, Any]], list[str], Optional[str]]:
    """
    Returns: (data_dict | None, missing_fields, raw_llm_output | None)

    If OpenAI key is missing -> regex fallback.
    """
    if not os.getenv("OPENAI_API_KEY") or OpenAI is None:
        data, missing = _regex_fallback(text)
        return data, missing, None

    client = OpenAI()

    schema = RunnerInput.model_json_schema()
    # OpenAI Structured Outputs guide: https://developers.openai.com/api/docs/guides/structured-outputs citeturn2view0
    # We'll ask for strict JSON schema adherence.
    prompt = (
        "Wyciągnij z tekstu dane biegacza do predykcji czasu półmaratonu.\n"
        "Zwróć WYŁĄCZNIE obiekt JSON zgodny z podanym schematem.\n\n"
        f"TEKST UŻYTKOWNIKA:\n{text}"
    )

    try:
        resp = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            input=prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "runner_input",
                    "schema": schema,
                    "strict": True,
                }
            },
        )
        raw = getattr(resp, "output_text", None) or ""
        # The SDK typically returns JSON text in output_text for structured outputs
        import json
        data = json.loads(raw)

        # validate with pydantic
        parsed = RunnerInput(**data)

        # normalize sex to M/F
        sex = parsed.sex.upper().strip()
        if sex == "K":
            sex = "F"
        data = {"name": parsed.name, "sex": sex, "age": parsed.age, "time_5k": parsed.time_5k}

        # final check time format
        if time_str_to_seconds(data["time_5k"]) is None:
            return None, ["czas 5 km w formacie HH:MM:SS"], raw

        return data, [], raw

    except ValidationError as e:
        # pydantic schema mismatch
        return None, ["imie", "plec", "wiek", "czas 5 km"], str(e)
    except Exception as e:
        # network / API / JSON errors
        data, missing = _regex_fallback(text)
        return data, missing, f"LLM_ERROR: {e}"
