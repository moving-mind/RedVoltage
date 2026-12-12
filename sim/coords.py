"""
sim/coords.py - Earth Rotation, Coordinate Conversions & Ground-Station Visibility
================================================================================
Beginner-friendly helper functions used by Person A's simulation scripts:
  1. Convert UTC timestamps to Julian Dates (needed by SGP4 and Earth rotation).
  2. Compute GMST (Greenwich Mean Sidereal Time) = how much Earth has rotated.
  3. Convert satellite coordinates from TEME (space-fixed frame used by SGP4)
     to ECEF (Earth-fixed frame) and then to (longitude, latitude, altitude).
  4. Compute elevation angle and distance (slant range) from our Bengaluru
     ground station to every satellite.
  5. Check whether it is local night at Bengaluru (optical telescopes only work
     at night).

All math is vectorized with NumPy so it runs fast even for 800+ satellites.
"""

from datetime import datetime, timezone
import numpy as np
from sgp4.api import jday

# ---------------------------------------------------------------------------
# Standard Earth constants (WGS-84 ellipsoid & gravity)
# ---------------------------------------------------------------------------
R_EARTH_KM = 6378.137                 # Equatorial radius of Earth (km)
F_EARTH = 1.0 / 298.257223563         # Earth flattening (poles are slightly squashed)
E2_EARTH = F_EARTH * (2.0 - F_EARTH)  # First eccentricity squared
MU_EARTH_KM3_S2 = 398600.4418         # Earth gravitational constant GM (km^3 / s^2)
J2_EARTH = 1.08262668e-3              # Earth oblateness perturbation constant (J2)


def parse_utc(utc_str: str) -> datetime:
    """Parse an ISO UTC string like '2026-12-12T00:00:00Z' into a UTC datetime."""
    clean = utc_str.replace("Z", "+00:00")
    dt = datetime.fromisoformat(clean)
    return dt.astimezone(timezone.utc)


def utc_to_jd_arrays(start_utc: str, t_sec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a start UTC time and an array of elapsed seconds `t_sec`
    into `(jd, fr)` Julian Date arrays expected by `sgp4_array`.
    """
    dt = parse_utc(start_utc)
    jd0, fr0 = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6)
    t_days = np.asarray(t_sec, dtype=np.float64) / 86400.0
    total_fr = fr0 + t_days
    extra_days = np.floor(total_fr)
    jd = np.full_like(t_days, jd0, dtype=np.float64) + extra_days
    fr = total_fr - extra_days
    return jd, fr


def gmst_rad_from_jd(jd: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """
    Compute Greenwich Mean Sidereal Time (GMST) in radians (IAU-82 / Vallado).
    GMST tells us the angle Earth has spun around its north-south axis.
    """
    # Julian centuries since J2000.0 (2000-01-01 12:00:00 UTC)
    jd_full = np.asarray(jd, dtype=np.float64) + np.asarray(fr, dtype=np.float64)
    t_ut1 = (jd_full - 2451545.0) / 36525.0
    # GMST in seconds of time (86400 s = 2*pi radians)
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_ut1
        + 0.093104 * (t_ut1 ** 2)
        - 6.2e-6 * (t_ut1 ** 3)
    )
    gmst_sec = np.mod(gmst_sec, 86400.0)
    return gmst_sec * (2.0 * np.pi / 86400.0)


def teme_to_ecef(x_km: np.ndarray, y_km: np.ndarray, z_km: np.ndarray, gmst_rad: np.ndarray):
    """
    Rotate positions from TEME (space-fixed) to ECEF (Earth-fixed) using GMST.
    Rotating around the Z-axis by +GMST aligns the X-axis with the Greenwich meridian.
    """
    cos_g = np.cos(gmst_rad)
    sin_g = np.sin(gmst_rad)
    x_e = x_km * cos_g + y_km * sin_g
    y_e = -x_km * sin_g + y_km * cos_g
    z_e = np.asarray(z_km, dtype=np.float64)
    return x_e, y_e, z_e


def ecef_to_geodetic(x_e: np.ndarray, y_e: np.ndarray, z_e: np.ndarray):
    """
    Convert Earth-fixed (ECEF) coordinates in km to (lon_deg, lat_deg, alt_km)
    on the WGS-84 Earth ellipsoid.
    """
    lon_rad = np.arctan2(y_e, x_e)
    p = np.hypot(x_e, y_e)
    # Initial latitude guess
    lat_rad = np.arctan2(z_e, p * (1.0 - E2_EARTH))
    # 5 iterations give millimeter-level accuracy
    for _ in range(5):
        sin_lat = np.sin(lat_rad)
        n_rad = R_EARTH_KM / np.sqrt(1.0 - E2_EARTH * sin_lat * sin_lat)
        lat_rad = np.arctan2(z_e + E2_EARTH * n_rad * sin_lat, p)
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    n_rad = R_EARTH_KM / np.sqrt(1.0 - E2_EARTH * sin_lat * sin_lat)
    # Safe altitude calculation near poles and equator
    alt_km = np.where(
        np.abs(cos_lat) > 1e-6,
        p / np.where(np.abs(cos_lat) > 1e-6, cos_lat, 1.0) - n_rad,
        np.abs(z_e) / np.where(np.abs(sin_lat) > 1e-6, np.abs(sin_lat), 1.0) - n_rad * (1.0 - E2_EARTH),
    )
    return np.degrees(lon_rad), np.degrees(lat_rad), alt_km


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_km: float) -> np.ndarray:
    """Convert a single ground station (lat_deg, lon_deg, alt_km) to ECEF (km)."""
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    n_rad = R_EARTH_KM / np.sqrt(1.0 - E2_EARTH * sin_lat * sin_lat)
    x = (n_rad + alt_km) * cos_lat * cos_lon
    y = (n_rad + alt_km) * cos_lat * sin_lon
    z = (n_rad * (1.0 - E2_EARTH) + alt_km) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def compute_elev_range_from_station(
    x_teme: np.ndarray,
    y_teme: np.ndarray,
    z_teme: np.ndarray,
    gmst_rad: np.ndarray,
    station_lat_deg: float,
    station_lon_deg: float,
    station_alt_km: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute elevation angle (degrees above the horizon) and slant range (km)
    from a ground station to satellite positions in TEME coordinates.

    If elevation > 0 deg, the satellite is above the horizon.
    Sensors require higher minimum elevation (e.g. Radar > 10 deg, Optical > 15 deg,
    LiDAR > 20 deg) to avoid buildings, hills, and thick atmosphere near the horizon.
    """
    x_e, y_e, z_e = teme_to_ecef(x_teme, y_teme, z_teme, gmst_rad)
    sta_ecef = geodetic_to_ecef(station_lat_deg, station_lon_deg, station_alt_km)

    # Vector from ground station to satellite in ECEF
    dx = x_e - sta_ecef[0]
    dy = y_e - sta_ecef[1]
    dz = z_e - sta_ecef[2]
    slant_range_km = np.sqrt(dx * dx + dy * dy + dz * dz)

    # Local "Up" unit vector at the ground station (pointing straight into the sky)
    lat = np.radians(station_lat_deg)
    lon = np.radians(station_lon_deg)
    up_x = np.cos(lat) * np.cos(lon)
    up_y = np.cos(lat) * np.sin(lon)
    up_z = np.sin(lat)

    # Projection onto the Up direction gives sin(elevation)
    up_component = dx * up_x + dy * up_y + dz * up_z
    sin_elev = np.clip(up_component / np.maximum(slant_range_km, 1e-9), -1.0, 1.0)
    elev_deg = np.degrees(np.arcsin(sin_elev))
    return elev_deg, slant_range_km


def is_local_night(
    start_utc: str,
    t_sec: np.ndarray,
    station_lat_deg: float,
    station_lon_deg: float,
) -> np.ndarray:
    """
    Determine whether each timestamp `t_sec` is local night at the ground station.
    Uses a simple low-precision solar position formula (accurate to ~1 deg) and
    marks night when the Sun is more than 6 degrees below the horizon
    (end of civil twilight, dark enough for optical tracking).
    """
    jd, fr = utc_to_jd_arrays(start_utc, t_sec)
    n_days = (jd + fr) - 2451545.0  # Days since J2000.0

    # Mean longitude and mean anomaly of the Sun (degrees)
    mean_lon = np.mod(280.460 + 0.9856474 * n_days, 360.0)
    mean_anom = np.radians(np.mod(357.528 + 0.9856003 * n_days, 360.0))
    # Ecliptic longitude and obliquity
    ecl_lon = np.radians(mean_lon + 1.915 * np.sin(mean_anom) + 0.020 * np.sin(2.0 * mean_anom))
    obliq = np.radians(23.439 - 0.0000004 * n_days)

    # Sun unit vector in space-fixed (ECI/TEME) frame
    sx = np.cos(ecl_lon)
    sy = np.cos(obliq) * np.sin(ecl_lon)
    sz = np.sin(obliq) * np.sin(ecl_lon)

    # Rotate Sun direction into ECEF using GMST
    gmst = gmst_rad_from_jd(jd, fr)
    sx_e, sy_e, sz_e = teme_to_ecef(sx, sy, sz, gmst)

    # Dot product with ground station "Up" vector gives sin(Sun elevation)
    lat = np.radians(station_lat_deg)
    lon = np.radians(station_lon_deg)
    sin_sun_elev = (
        sx_e * (np.cos(lat) * np.cos(lon))
        + sy_e * (np.cos(lat) * np.sin(lon))
        + sz_e * np.sin(lat)
    )
    sun_elev_deg = np.degrees(np.arcsin(np.clip(sin_sun_elev, -1.0, 1.0)))
    return sun_elev_deg < -6.0
