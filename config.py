# Shared settings. Only Bhuvan edits this file.

from pathlib import Path


# --------------------------------------------------
# DIRECTORY PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLE_DIR = DATA_DIR / "sample"
OUT_DIR = DATA_DIR / "out"

DOCS_DIR = ROOT_DIR / "docs"
PLOTS_DIR = DOCS_DIR / "plots"


# --------------------------------------------------
# GENERAL SIMULATION SETTINGS
# --------------------------------------------------

SEED = 42

START_UTC = "2026-12-12T00:00:00Z"
DURATION_H = 24
STEP_S = 30
GLOBE_STEP_S = 60

N_REAL_OBJECTS = 50          # start with 50, then 300, then 800


# --------------------------------------------------
# GROUND STATION
# --------------------------------------------------

GROUND_STATION = (12.9716, 77.5946, 0.9)  # lat, lon, altitude in km (Bengaluru)


# --------------------------------------------------
# RISK SETTINGS
# --------------------------------------------------

LIDAR_SLOT_S = 10
CLUTTER_PER_HOUR = 30

SCREEN_RADIUS_KM = 1.0
BASELINE_RULE_KM = 5.0


# --------------------------------------------------
# CATALOGUE ERROR MODEL (ROLE C)
# --------------------------------------------------

CATALOGUE_ERROR = {
    "start_sigma_km": 1.0,
    "end_sigma_km": 3.0,
    "horizon_h": 24,
}
EVENTS_CONFIG = {
    "n_hero_conjunctions": 1,
    "n_other_conjunctions": 29,
    "n_decoys": 150,
    "n_manoeuvres": 3,
}


# --------------------------------------------------
# SENSOR CONFIGURATION (ROLE C)
# --------------------------------------------------

SENSORS = {
    "RADAR": {
        "range_sigma_m": 50.0,
        "angle_sigma_deg": 0.05,
        "min_elevation_deg": 10.0,
    },
    "OPTICAL": {
        "angle_sigma_arcsec": 2.0,
        "min_elevation_deg": 15.0,
        "night_only": True,
    },
    "LIDAR": {
        "range_sigma_m": 1.0,
        "min_elevation_deg": 20.0,
        "slot_s": LIDAR_SLOT_S,
        "targets_per_slot": 1,
        "missed_return_rate": 0.10,
    },
}
