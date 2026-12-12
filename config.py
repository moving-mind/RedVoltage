# Shared settings. Only Bhuvan edits this file.

from pathlib import Path


# --------------------------------------------------
# DIRECTORY PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR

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
CONJUNCTION_THRESHOLD_KM = 10.0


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
        "min_elev_deg": 10.0,
        "detect_prob": 0.90,
    },
    "OPTICAL": {
        "angle_sigma_arcsec": 2.0,
        "min_elev_deg": 15.0,
        "night_only": True,
        "detect_prob": 0.90,
    },
    "LIDAR": {
        "range_sigma_m": 1.0,
        "min_elev_deg": 20.0,
        "slot_s": LIDAR_SLOT_S,
        "targets_per_slot": 1,
        "missed_return_rate": 0.10,
        "detect_prob": 0.90,
    },
}

# --------------------------------------------------
# PUBLIC CATALOGUE AND SPACE-WEATHER SOURCES (ROLE A)
# --------------------------------------------------

CELESTRAK_GP_GROUPS = {
    "stations": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json",
    "starlink": "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=json",
    "cosmos-2251-debris": "https://celestrak.org/NORAD/elements/gp.php?GROUP=cosmos-2251-debris&FORMAT=json",
    "iridium-33-debris": "https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-33-debris&FORMAT=json",
    "fengyun-1c-debris": "https://celestrak.org/NORAD/elements/gp.php?GROUP=fengyun-1c-debris&FORMAT=json",
    "active": "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json",
}

CELESTRAK_MIRROR_GP_GROUPS = {}

CELESTRAK_SATCAT_URL = "https://celestrak.org/satcat/records.php?FORMAT=CSV"

SATNOGS_CATALOG_FALLBACK_URL = None

CELESTRAK_SPACE_WEATHER_URL = "https://celestrak.org/SpaceData/SW-Last5Years.csv"

NOAA_SWPC_SOLAR_URL = "https://services.swpc.noaa.gov/text/daily-solar-indices.txt"

NOAA_SWPC_GEOMAG_URL = "https://services.swpc.noaa.gov/text/daily-geomagnetic-indices.txt"
