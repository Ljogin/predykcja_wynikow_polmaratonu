import re
from typing import Optional


def time_str_to_seconds(value: str) -> Optional[int]:
    """
    Convert HH:MM:SS to seconds. Returns None if invalid/DNS/DNF.
    """
    if value is None:
        return None
    value = str(value).strip()
    if value.upper() in {"DNS", "DNF", "", "NONE", "NAN"}:
        return None
    m = re.match(r"^\s*(\d{1,2}):(\d{2}):(\d{2})\s*$", value)
    if not m:
        return None
    h, mi, s = map(int, m.groups())
    return h * 3600 + mi * 60 + s


def seconds_to_hms(seconds: int) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"
