# src/backend/app/geo_lookup.py
from __future__ import annotations
import os
import pandas as pd
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Optional, Tuple

CSV_PATH = os.getenv("RENTALS_CSV", "sample_data/apartments_for_rent_classified_100K.csv")

def _safe_float(x):
    try:
        return float(x)
    except Exception:
        return None

@lru_cache(maxsize=1)
def load_city_lookup(csv_path: str = CSV_PATH):
    """
    Строит lookup из CSV:
      - city_lower -> (state, lat, lon) — берём самый частый штат для города
      - city_lower|state_upper -> (lat, lon) — точное попадание по паре
    Возвращает два словаря.
    """
    # читаем CSV с fallback кодировкой
    try:
        df = pd.read_csv(csv_path, delimiter=";", encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, delimiter=";", encoding="latin-1", low_memory=False)

    # оставляем нужные колонки, чистим
    cols = ["cityname", "state", "latitude", "longitude"]
    df = df[[c for c in cols if c in df.columns]].copy()
    df["cityname"] = df["cityname"].astype(str).str.strip()
    df["state"] = df["state"].astype(str).str.strip().str.upper()
    df["city_lower"] = df["cityname"].str.lower()
    df["lat"] = df["latitude"].apply(_safe_float)
    df["lon"] = df["longitude"].apply(_safe_float)

    # счётчик (city_lower -> самый частый state)
    city_to_states = defaultdict(Counter)
    # для пары (city_lower, state) — собираем координаты
    pair_to_coords = defaultdict(list)

    for _, r in df.iterrows():
        city = r.get("city_lower")
        state = r.get("state")
        lat = r.get("lat")
        lon = r.get("lon")
        if not city or not state:
            continue
        city_to_states[city][state] += 1
        if lat is not None and lon is not None:
            pair_to_coords[(city, state)].append((lat, lon))

    # city_lower -> (state*, lat, lon)  (state* — самый частый по датасету)
    city_lookup = {}
    for city, counter in city_to_states.items():
        best_state, _ = counter.most_common(1)[0]
        coords_list = pair_to_coords.get((city, best_state), [])
        if coords_list:
            # берём среднее по координатам как репрезентативную точку
            lat = sum(x for x, _ in coords_list) / len(coords_list)
            lon = sum(y for _, y in coords_list) / len(coords_list)
            city_lookup[city] = (best_state, lat, lon)
        else:
            # координат для этого штата нет — попробуем любые для города
            any_pair = None
            for (c, s), coords_list2 in pair_to_coords.items():
                if c == city and coords_list2:
                    any_pair = (s, coords_list2)
                    break
            if any_pair:
                s, coords = any_pair
                lat = sum(x for x, _ in coords) / len(coords)
                lon = sum(y for _, y in coords) / len(coords)
                city_lookup[city] = (s, lat, lon)
            else:
                city_lookup[city] = (best_state, None, None)

    # точный словарь по паре город+штат
    pair_lookup = {}
    for (city, state), coords_list in pair_to_coords.items():
        lat = sum(x for x, _ in coords_list) / len(coords_list)
        lon = sum(y for _, y in coords_list) / len(coords_list)
        pair_lookup[f"{city}|{state}"] = (lat, lon)

    return city_lookup, pair_lookup

def lookup_city(city_raw: str, state_hint: Optional[str] = None) -> Optional[Tuple[str, Optional[float], Optional[float]]]:
    """
    Возвращает (state, lat, lon) для города, опционально учитывая подсказанный штат.
    """
    if not city_raw:
        return None
    city = city_raw.strip().lower()
    state_hint_up = state_hint.strip().upper() if state_hint else None

    city_lookup, pair_lookup = load_city_lookup()

    if state_hint_up:
        key = f"{city}|{state_hint_up}"
        if key in pair_lookup:
            lat, lon = pair_lookup[key]
            return state_hint_up, lat, lon
        # если точной пары нет — попробуем общий city_lookup
    if city in city_lookup:
        return city_lookup[city]

    return None
