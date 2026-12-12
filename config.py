# Shared settings. Only Bhuvan edits this file.
SEED = 42
START_UTC = "2026-12-12T00:00:00Z"
DURATION_H = 24
STEP_S = 30
N_REAL_OBJECTS = 50          # start with 50, then 300, then 800
LIDAR_SLOT_S = 10
GROUND_STATION = (12.9716, 77.5946, 0.9)   # lat, lon, altitude in km (Bengaluru)
SCREEN_RADIUS_KM = 1.0       # a real danger is a miss under 1 km
BASELINE_RULE_KM = 5.0       # the old fixed-distance alert rule