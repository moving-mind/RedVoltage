"""Conservative sensor association and tracking for RedVoltage."""

import numpy as np
import pandas as pd

import config


CATALOGUE_COLUMNS = [
    "t_sec",
    "object_id",
    "x_km",
    "y_km",
    "z_km",
    "vx_kms",
    "vy_kms",
    "vz_kms",
]

OBSERVATION_COLUMNS = [
    "t_sec",
    "sensor",
    "x_km",
    "y_km",
    "z_km",
    "sigma_km",
]

OUTPUT_COLUMNS = [
    "mode",
    "t_sec",
    "object_id",
    "x_km",
    "y_km",
    "z_km",
    "vx_kms",
    "vy_kms",
    "vz_kms",
    "sigma_km",
    "n_obs",
    "sensors",
]


def validate_inputs(catalogue, observations):
    """Validate catalogue and observation inputs."""

    missing_catalogue = (
        set(CATALOGUE_COLUMNS) - set(catalogue.columns)
    )

    missing_observations = (
        set(OBSERVATION_COLUMNS) - set(observations.columns)
    )

    if missing_catalogue:
        raise ValueError(
            f"Catalogue missing columns: {sorted(missing_catalogue)}"
        )

    if missing_observations:
        raise ValueError(
            f"Observations missing columns: {sorted(missing_observations)}"
        )

    if catalogue.duplicated(
        subset=["t_sec", "object_id"]
    ).any():
        raise ValueError("Duplicate catalogue timestamp/object records.")

    catalogue_numeric = catalogue[CATALOGUE_COLUMNS].to_numpy(
        dtype=float
    )

    observation_numeric_columns = [
        "t_sec",
        "x_km",
        "y_km",
        "z_km",
        "sigma_km",
    ]

    observation_numeric = observations[
        observation_numeric_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(catalogue_numeric).all():
        raise ValueError("Catalogue contains NaN or infinite values.")

    if not np.isfinite(observation_numeric).all():
        raise ValueError("Observations contain NaN or infinite values.")

    if (observations["sigma_km"] <= 0).any():
        raise ValueError("Observation uncertainty must be positive.")

    allowed_sensors = {"RADAR", "OPTICAL"}

    if not set(observations["sensor"].unique()).issubset(
        allowed_sensors
    ):
        raise ValueError("Unexpected sensor type in observations.")

    return True



def associate_observations(catalogue, observations):
    """Associate sensor observations with nearest catalogue states.

    Hidden truth labels and clutter flags are deliberately not used.
    """

    validate_inputs(catalogue, observations)

    gates = {
        "OPTICAL": 1.0,
        "RADAR": 5.0,
    }

    associations = []
    rejected = []

    catalogue_by_time = {
        t_sec: group.reset_index(drop=True)
        for t_sec, group in catalogue.groupby("t_sec")
    }

    for observation in observations.sort_values(
        ["t_sec", "sensor"]
    ).to_dict("records"):

        t_sec = observation["t_sec"]
        sensor = observation["sensor"]

        candidates = catalogue_by_time.get(t_sec)

        if candidates is None or candidates.empty:
            rejected.append({
                **observation,
                "reason": "NO_CATALOGUE_AT_TIMESTAMP",
            })
            continue

        observed_position = np.array([
            observation["x_km"],
            observation["y_km"],
            observation["z_km"],
        ])

        candidate_positions = candidates[
            ["x_km", "y_km", "z_km"]
        ].to_numpy(dtype=float)

        distances = np.linalg.norm(
            candidate_positions - observed_position,
            axis=1,
        )

        nearest_index = int(np.argmin(distances))
        nearest_distance = float(distances[nearest_index])

        if nearest_distance > gates[sensor]:
            rejected.append({
                **observation,
                "nearest_distance_km": nearest_distance,
                "reason": "OUTSIDE_ASSOCIATION_GATE",
            })
            continue

        candidate = candidates.iloc[nearest_index]

        associations.append({
            "t_sec": t_sec,
            "object_id": candidate["object_id"],
            "sensor": sensor,
            "x_km": observation["x_km"],
            "y_km": observation["y_km"],
            "z_km": observation["z_km"],
            "sigma_km": observation["sigma_km"],
            "association_distance_km": nearest_distance,
        })

    association_columns = [
        "t_sec",
        "object_id",
        "sensor",
        "x_km",
        "y_km",
        "z_km",
        "sigma_km",
        "association_distance_km",
    ]

    rejected_columns = list(observations.columns) + [
        "nearest_distance_km",
        "reason",
    ]

    return (
        pd.DataFrame(associations, columns=association_columns),
        pd.DataFrame(rejected, columns=rejected_columns),
    )



def fuse_observations(associations):
    """Fuse accepted observations for each object and timestamp.

    Position corrections are enabled only when at least one
    OPTICAL observation is present.

    Multiple measurements are combined using inverse-variance
    weighting.
    """

    required = [
        "t_sec",
        "object_id",
        "sensor",
        "x_km",
        "y_km",
        "z_km",
        "sigma_km",
    ]

    missing = set(required) - set(associations.columns)

    if missing:
        raise ValueError(
            f"Association data missing columns: {sorted(missing)}"
        )

    results = []

    for (t_sec, object_id), group in associations.groupby(
        ["t_sec", "object_id"]
    ):

        if "OPTICAL" not in set(group["sensor"]):
            continue

        positions = group[
            ["x_km", "y_km", "z_km"]
        ].to_numpy(dtype=float)

        sigmas = group["sigma_km"].to_numpy(dtype=float)

        if not np.isfinite(positions).all():
            raise ValueError("Non-finite measurement position.")

        if not np.isfinite(sigmas).all() or (sigmas <= 0).any():
            raise ValueError("Invalid measurement uncertainty.")

        weights = 1.0 / np.square(sigmas)

        fused_position = np.average(
            positions,
            axis=0,
            weights=weights,
        )

        fused_sigma = float(
            np.sqrt(1.0 / weights.sum())
        )

        results.append({
            "t_sec": t_sec,
            "object_id": object_id,
            "x_km": fused_position[0],
            "y_km": fused_position[1],
            "z_km": fused_position[2],
            "sigma_km": fused_sigma,
            "n_obs": len(group),
            "sensors": ",".join(sorted(group["sensor"].unique())),
        })

    columns = [
        "t_sec",
        "object_id",
        "x_km",
        "y_km",
        "z_km",
        "sigma_km",
        "n_obs",
        "sensors",
    ]

    return pd.DataFrame(results, columns=columns)



def build_tracking_table(catalogue, accepted, fused):
    """Build CAT_ONLY and FUSED_NO_LIDAR tracking outputs."""

    validate_inputs(catalogue, accepted)

    cat = catalogue.copy()
    cat["object_id"] = cat["object_id"].astype(int)

    # Catalogue uncertainty increases over the configured horizon.
    fraction = (
        cat["t_sec"] / (config.CATALOGUE_ERROR["horizon_h"] * 3600)
    ).clip(0, 1)

    cat_sigma = (
        config.CATALOGUE_ERROR["start_sigma_km"]
        + fraction * (
            config.CATALOGUE_ERROR["end_sigma_km"]
            - config.CATALOGUE_ERROR["start_sigma_km"]
        )
    )

    cat_only = cat.copy()
    cat_only["mode"] = "CAT_ONLY"
    cat_only["sigma_km"] = cat_sigma
    cat_only["n_obs"] = 0
    cat_only["sensors"] = "CATALOGUE"

    fused_tracks = cat.copy()
    fused_tracks["mode"] = "FUSED_NO_LIDAR"
    fused_tracks["sigma_km"] = cat_sigma

    observation_counts = (
        accepted.groupby(["t_sec", "object_id"])
        .size()
        .to_dict()
    )

    sensor_names = (
        accepted.groupby(["t_sec", "object_id"])["sensor"]
        .apply(lambda values: ",".join(sorted(set(values))))
        .to_dict()
    )

    fused_tracks["n_obs"] = [
        observation_counts.get((t, obj), 0)
        for t, obj in zip(
            fused_tracks["t_sec"],
            fused_tracks["object_id"],
        )
    ]

    fused_tracks["sensors"] = [
        sensor_names.get((t, obj), "CATALOGUE")
        for t, obj in zip(
            fused_tracks["t_sec"],
            fused_tracks["object_id"],
        )
    ]

    # Apply only optical-supported corrections.
    for row in fused.itertuples(index=False):
        mask = (
            (fused_tracks["t_sec"] == row.t_sec)
            & (fused_tracks["object_id"] == int(row.object_id))
        )

        fused_tracks.loc[mask, ["x_km", "y_km", "z_km"]] = [
            row.x_km, row.y_km, row.z_km
        ]

        fused_tracks.loc[mask, "sigma_km"] = row.sigma_km

    result = pd.concat(
        [cat_only, fused_tracks],
        ignore_index=True,
    )

    return result[OUTPUT_COLUMNS]
