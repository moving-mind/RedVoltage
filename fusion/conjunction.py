import numpy as np
import pandas as pd


def calculate_closest_approach(r_a, v_a, r_b, v_b, interval_sec=30.0):
    relative_position = np.asarray(r_a) - np.asarray(r_b)
    relative_velocity = np.asarray(v_a) - np.asarray(v_b)

    velocity_squared = np.dot(relative_velocity, relative_velocity)

    if velocity_squared == 0:
        dt = 0.0
    else:
        dt = -np.dot(relative_position, relative_velocity) / velocity_squared

    dt = max(0.0, min(interval_sec, dt))

    predicted = relative_position + relative_velocity * dt

    miss_distance = np.linalg.norm(predicted)
    relative_speed = np.linalg.norm(relative_velocity)

    return dt, miss_distance, relative_speed


def screen_conjunctions(states, interval_sec=30.0):
    required = [
        "t_sec", "object_id",
        "x_km", "y_km", "z_km",
        "vx_kms", "vy_kms", "vz_kms"
    ]

    missing = set(required) - set(states.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if states[required].isnull().any().any():
        raise ValueError("State data contains missing values")

    results = []

    for t_sec, group in states.groupby("t_sec"):
        records = group.sort_values("object_id").to_dict("records")

        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                a, b = records[i], records[j]

                r_a = [a["x_km"], a["y_km"], a["z_km"]]
                r_b = [b["x_km"], b["y_km"], b["z_km"]]
                v_a = [a["vx_kms"], a["vy_kms"], a["vz_kms"]]
                v_b = [b["vx_kms"], b["vy_kms"], b["vz_kms"]]

                dt, miss, speed = calculate_closest_approach(
                    r_a, v_a, r_b, v_b, interval_sec
                )

                results.append({
                    "t_sec": t_sec,
                    "obj_a": a["object_id"],
                    "obj_b": b["object_id"],
                    "tca_sec": t_sec + dt,
                    "miss_km_est": miss,
                    "rel_speed_kms": speed
                })

    return pd.DataFrame(results)
