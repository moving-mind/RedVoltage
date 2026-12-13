import numpy as np
import pandas as pd
import config


def calculate_closest_approach(
    r_a, v_a, r_b, v_b, interval_sec=30.0
):
    """
    Estimate closest approach using constant relative velocity.

    This is a linear approximation over interval_sec.
    It does not model orbital curvature or perturbations.
    """

    if not np.isfinite(interval_sec) or interval_sec <= 0:
        raise ValueError("interval_sec must be positive and finite")

    relative_position = np.asarray(r_a, dtype=float) - np.asarray(r_b, dtype=float)
    relative_velocity = np.asarray(v_a, dtype=float) - np.asarray(v_b, dtype=float)

    if relative_position.shape != (3,) or relative_velocity.shape != (3,):
        raise ValueError("Position and velocity vectors must have 3 elements")

    if not np.isfinite(relative_position).all():
        raise ValueError("Position vectors must contain only finite values")

    if not np.isfinite(relative_velocity).all():
        raise ValueError("Velocity vectors must contain only finite values")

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


def screen_conjunctions(
    states,
    interval_sec=30.0,
    miss_distance_threshold_km=None
):
    """
    Screen object pairs for potential conjunctions.

    Only pairs whose estimated miss distance is within the
    configurable threshold are returned.

    Assumption: relative velocity remains constant during each
    screening interval. This approximation is suitable for the
    current MVP but does not account for orbital curvature,
    gravity-related changes in velocity, or other perturbations.
    """

    if not np.isfinite(interval_sec) or interval_sec <= 0:
        raise ValueError("interval_sec must be positive and finite")

    if miss_distance_threshold_km is None:
        miss_distance_threshold_km = config.CONJUNCTION_THRESHOLD_KM

    if (
        not np.isfinite(miss_distance_threshold_km)
        or miss_distance_threshold_km <= 0
    ):
        raise ValueError(
            "miss_distance_threshold_km must be positive and finite"
        )

    required = [
        "t_sec", "object_id",
        "x_km", "y_km", "z_km",
        "vx_kms", "vy_kms", "vz_kms"
    ]

    missing = set(required) - set(states.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    numeric_columns = [
        "t_sec", "x_km", "y_km", "z_km",
        "vx_kms", "vy_kms", "vz_kms"
    ]

    numeric_data = states[numeric_columns].to_numpy(dtype=float)

    if not np.isfinite(numeric_data).all():
        raise ValueError(
            "State data contains NaN or infinite values"
        )

    if states.duplicated(
        subset=["t_sec", "object_id"]
    ).any():
        raise ValueError(
            "Duplicate (t_sec, object_id) combinations found"
        )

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

                if miss <= miss_distance_threshold_km:
                    results.append({
                        "t_sec": t_sec,
                        "obj_a": a["object_id"],
                        "obj_b": b["object_id"],
                        "tca_sec": t_sec + dt,
                        "miss_km_est": miss,
                        "rel_speed_kms": speed
                    })

    columns = [
        "t_sec", "obj_a", "obj_b",
        "tca_sec", "miss_km_est", "rel_speed_kms"
    ]

    return pd.DataFrame(results, columns=columns)
