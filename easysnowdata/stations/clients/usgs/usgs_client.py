"""
clients/usgs/usgs_client.py
===========================
Python client for the snow stations of the U.S. Geological Survey, through the
USGS Water Data OGC APIs (``api.waterdata.usgs.gov``, API v1).

Primary use case: hourly snow water equivalent, snow depth, snow density and
snowpack liquid water content from the high-elevation meteorological stations
the USGS runs in Colorado's headwaters (Taylor Pass, Independence Pass,
Senator Beck, Lake Irwin, Ptarmigan, Berthoud Pass, Cameron Pass and others,
roughly 2,650–3,720 m), most of them installed from 2021 on as part of the
Next Generation Water Observing System (NGWOS) in the Upper Colorado River
Basin.  The same network includes a few stations in Wyoming's Bighorn
Mountains, New York (Catskills, Adirondacks), California (Bucks Summit), and
road-weather and stream sites in New England and New York that measure snow
depth beside a road or a stream.  The met stations also report air
temperature, humidity, wind, pressure, radiation, soil moisture and more,
which this client serves as non-default variables.

None of these stations is in NRCS AWDB: AWDB's 978 ``…:USGS`` stations are
all streamgages and ditches (checked 2026-12-10).

Data source       : https://api.waterdata.usgs.gov/ogcapi/v1
Documentation     : https://api.waterdata.usgs.gov/docs/ogcapi/ (OpenAPI at
                    ``/ogcapi/v1/openapi``; field definitions at
                    ``/collections/<name>/schema``)
Authentication    : none needed.  An API key (free, from
                    https://api.waterdata.usgs.gov/signup/) raises the rate
                    limits; easysnowdata's optional ``usgs`` auth provider reads
                    it from ``API_USGS_PAT``, the variable USGS's own
                    ``dataretrieval`` package uses, and the client sends it as
                    the ``X-Api-Key`` header, only to
                    ``https://api.waterdata.usgs.gov``.  The limits themselves
                    are not published.
Licence           : public domain.  The DataCite record of the citation DOI
                    (doi:10.5066/F7P55KJN, "USGS Water Data for the Nation")
                    gives CC0 1.0.
API version       : v1.  ``/ogcapi/v0`` still answered on 2026-12-10 with the
                    same collections; the client uses v1.

Collections used
----------------
- ``time-series-metadata`` — one row per time series: ``parameter_code``,
  ``statistic_id``, ``computation_identifier`` (``Instantaneous``,
  ``Decumulated``, ``Mean``, ``Max``, ``Sum``, …),
  ``computation_period_identifier`` (``Points`` or ``Daily``),
  ``unit_of_measure``, ``begin`` / ``end`` (UTC in ``begin_utc`` /
  ``end_utc``), ``primary``, ``sublocation_identifier`` and
  ``web_description``.  Snow stations are found by asking it for the four
  snow parameter codes (:data:`SNOW_PARAMETERS`).
- ``field-measurements-metadata`` and ``field-measurements`` — manual
  readings made on site visits (``interval="periodic"``).  For snow these are
  reference readings of snow depth at the road-weather masts.
- ``monitoring-locations`` — name, position, altitude (feet), state and
  county FIPS codes, time zone, site type.
- ``continuous`` — the instantaneous values of a time series, filtered by
  ``time_series_id`` (``interval="instantaneous"`` and ``"hourly"``).
- ``daily`` — USGS's own daily values (``interval="daily"``), filtered by
  ``time_series_id``.

Known limits and quirks (checked 2026-12-10)
--------------------------------------------
- At most 50,000 features per page (``limit=50001`` answers HTTP 400 "Limit of
  50000 exceeded"); the next page is the response's ``rel="next"`` link.  A
  10-minute series passes 50,000 values in under a year.
- A ``continuous`` request may span at most 1,100 days (HTTP 400 "the query
  must be limited to 1100 day(s) or less").  The client asks for windows of
  at most :data:`_CONTINUOUS_WINDOW_DAYS`.  ``daily`` has no such limit (78
  years in one request).
- ``time`` takes RFC 3339 date-times; the client always sends full UTC
  date-times for ``continuous``.  A bare-date interval returned a partial
  day.
- Values are strings; missing values are ``null``.  ``qualifier`` is a list
  of words (``["LESSTHAN", "SEASONAL"]``) or ``null``.  The words seen on the
  snow series are ``LESSTHAN``, ``SEASONAL``, ``ESTIMATED``, ``UNAVAIL`` and
  ``EQUIP``.  The API documents none of them: its migration guide says the
  qualifier description is "Not currently available".  They are passed on
  verbatim.
- Most snow stations have **no daily values**: the ``daily`` collection has
  none for any SWE series and for every snow-depth series but one (Cambridge
  Reservoir, MA: daily maximum depth).  Ask for ``interval="hourly"`` for the
  met stations; resampling to daily is left to the caller (DESIGN.md §4: the
  ``global_snow_networks`` pipeline resamples where no native daily series
  exists).
- The SWE and snow-depth series carry USGS ``thresholds`` with
  ``SuppressData: true`` (Taylor Pass SWE: below 0 and above 2,000 mm), so
  values outside them are already withheld by the service.
- A station can have two series of one parameter (Biscuit Brook, NY: SWE
  from a "Potassium" and a "Thalium" sensor; road-weather sites: air
  temperature at several mast heights), so every record carries ``sensor``
  (the ``time_series_id``); ``get_data(sensors=…)`` picks series.
- The monitoring-location pages (``waterdata.usgs.gov/monitoring-location/
  <number>/``, the form USGS's own NGWOS page links) answered HTTP 403 to an
  automated request; the URL is built, not checked.

Not served
----------
- ``81026`` "Water content, snow" (inches): daily **sums** at NOAA cooperative
  stations in Wisconsin, 1901–1978.  A daily sum is not snow on the ground,
  and the series are mirrors of NOAA records (GHCN-Daily has the originals).
- ``82300`` snow depth as a daily **sum** (one New Mexico station,
  2005–2016): a sum of depths is not a depth.  Its instantaneous and daily
  mean series are served.
- Instantaneous ``00045`` precipitation: the instantaneous form can be a
  cumulative gauge reading; only the ``Decumulated`` (per-interval) and daily
  ``Sum`` series are served.
- Stream, water-quality and pavement parameters (discharge, gage height,
  conductance, road-surface state): use ``dataretrieval.waterdata``.

Design principles
-----------------
- Metric-first (DESIGN.md §3.5): SWE and depth in cm, density in % (kg/m³ ÷
  10, i.e. the volume fraction of water), wind in km/h, pressure in hPa,
  precipitation in mm.  Every series' ``unit_of_measure`` is checked against
  :data:`VARIABLES`; a mismatch raises rather than converting wrongly.
- Intervals: ``"instantaneous"`` (every value of the series),
  ``"hourly"`` (the values stamped on the hour, UTC; at the met stations
  that is all of them), ``"daily"`` (USGS daily values only) and
  ``"periodic"`` (field measurements).  Anything else raises.
- ``date`` is the UTC date for sub-daily records and the date USGS gives a
  daily value (a local date; the API does not document the day boundary).
- Sub-daily and periodic records carry ``datetime`` (ISO 8601, UTC offset).
- Every record carries ``sensor`` (series id) and ``approval_status``
  (``"Approved"`` or ``"Provisional"``); daily records add ``statistic``
  (``"mean"``, ``"max"``, ``"sum"``).  ``include_flags=True`` adds ``flag``:
  the approval status followed by any qualifiers, ``;``-joined
  (``"Provisional;LESSTHAN"``).
- Plausibility bounds per type (``_BOUNDS``); values outside are ``None``.
- ``status`` is "Active" when any series at the station has a value from the
  last 90 days.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import urlparse

import requests

from .._common import chunk as _chunk
from .._common import coerce_list as _coerce_list
from .._common import date_str as _date_str
from .._common import filter_by_bbox as _filter_by_bbox
from .._common import request_with_retries
from .._common import to_float as _to_float

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

BASE_URL = "https://api.waterdata.usgs.gov/ogcapi/v1"
DOC_URL = "https://api.waterdata.usgs.gov/docs/ogcapi/"
SIGNUP_URL = "https://api.waterdata.usgs.gov/signup/"
CITATION_DOI = "https://doi.org/10.5066/F7P55KJN"
#: The monitoring-location page; ``{}`` is the number without ``USGS-``.
STATION_URL = "https://waterdata.usgs.gov/monitoring-location/{}/"

#: The only host the API key is sent to.
_KEY_HOST = "api.waterdata.usgs.gov"

#: Parameter codes whose series make a station a snow station.
SNOW_PARAMETERS: tuple[str, ...] = ("72341", "72189", "72198", "82300")

#: Agency prefix of a monitoring-location id.
AGENCY_PREFIX = "USGS-"

_PAGE_LIMIT = 50_000
#: The API refuses a ``continuous`` request spanning more than 1,100 days.
_CONTINUOUS_WINDOW_DAYS = 1000
#: Ids per request; series ids are 32 characters, so 100 stay far below the
#: API's URL limit.
_ID_CHUNK = 100

_DEFAULT_TIMEOUT = 120
_DEFAULT_RETRIES = 3
_DEFAULT_BACKOFF = 4

#: A station with a value this recent is Active.
_ACTIVE_DAYS = 90

#: Plausibility bounds per type, output units (DESIGN.md §3.6).
_BOUNDS: dict[str, tuple[float, float]] = {
    "swe": (0.0, 1500.0),  # cm
    "snwd": (0.0, 1500.0),  # cm
    "density": (0.0, 100.0),  # %
    "temp": (-60.0, 50.0),  # °C
    "rh": (0.0, 100.0),  # %
    "wind_spd": (0.0, 400.0),  # km/h
    "wind_gust": (0.0, 400.0),  # km/h
    "wind_dir": (0.0, 360.0),  # degrees
    "baro": (300.0, 1100.0),  # hPa
    "precip": (0.0, 500.0),  # mm per interval
    "solar": (0.0, 1500.0),  # W/m²
    "soil_moisture": (0.0, 100.0),  # %
}

#: USGS statistic codes the client emits, by name.
STATISTICS: dict[str, str] = {
    "00001": "max",
    "00002": "min",
    "00003": "mean",
    "00006": "sum",
    "00011": "instantaneous",
}

_SOURCE_CONTINUOUS = f"USGS Water Data API v1, continuous — {BASE_URL}"
_SOURCE_DAILY = f"USGS Water Data API v1, daily — {BASE_URL}"

#: State FIPS code → postal abbreviation, for ``state``.
_STATE_POSTAL: dict[str, str] = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO",
    "09": "CT", "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI",
    "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY",
    "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
    "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH",
    "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
    "54": "WV", "55": "WI", "56": "WY", "60": "AS", "66": "GU", "69": "MP",
    "72": "PR", "78": "VI",
}  # fmt: skip

# ── Public variable / flag tables ────────────────────────────────────────────


def _var(
    name: str,
    type_: str,
    units: str,
    output_units: str,
    scale: float,
    description: str,
    notes: str = "",
    *,
    continuous: tuple[str, ...] = ("Instantaneous",),
    daily: tuple[str, ...] = ("00003",),
) -> dict:
    return {
        "name": name,
        "type": type_,
        "units": units,
        "output_units": output_units,
        "scale": scale,
        "source": _SOURCE_CONTINUOUS if continuous else _SOURCE_DAILY,
        "description": description,
        "notes": notes,
        # computation_identifier values served as instantaneous/hourly
        "continuous": continuous,
        # statistic_id values served as daily, in order of preference
        "daily": daily,
    }


#: Variables served by :meth:`USGSClient.get_data`, keyed by USGS parameter
#: code.  ``units`` is the ``unit_of_measure`` the API states for the series.
VARIABLES: dict[str, dict] = {
    # ── snow (default) ──
    "72341": _var(
        "Water content, snow",
        "swe",
        "mm",
        "cm",
        0.1,
        "Snow water equivalent from an automatic sensor.",
        "Served in mm; returned in cm (× 0.1). Biscuit Brook (NY) has two "
        "series, from sensors described as 'Potassium' and 'Thalium'.",
        daily=("00003", "00001"),
    ),
    "72189": _var(
        "Snow depth",
        "snwd",
        "m",
        "cm",
        100.0,
        "Snow depth from an automatic sensor.",
        "Served in m; returned in cm (× 100).",
        daily=("00003", "00001"),
    ),
    "72198": _var(
        "Snow depth",
        "snwd",
        "ft",
        "cm",
        30.48,
        "Snow depth, served in feet (road-weather and stream sites in New "
        "England and New York).",
        "Returned in cm (× 30.48). Some sites measure beside a road "
        "('Measured adjacent to roadway'). Cambridge Reservoir (MA) has the "
        "only daily snow series: the daily maximum (statistic 'max').",
        daily=("00003", "00001"),
    ),
    "82300": _var(
        "Snow depth",
        "snwd",
        "in",
        "cm",
        2.54,
        "Snow depth, served in inches.",
        "Returned in cm (× 2.54). The daily 'Sum' series of this parameter is "
        "not served (a sum of depths is not a depth).",
        daily=("00003", "00001"),
    ),
    # ── snowpack ──
    "72392": _var(
        "Snow density",
        "density",
        "kg/m^3",
        "%",
        0.1,
        "Bulk snow density from an automatic sensor.",
        "Served in kg/m³; returned as % (÷ 10: the volume fraction of water, "
        "the unit DESIGN.md §3.5 gives density).",
    ),
    "72393": _var(
        "Liquid water content snowpack",
        "other",
        "%",
        "%",
        1.0,
        "Liquid water content of the snowpack.",
    ),
    "72394": _var(
        "Snow drift mass flux density",
        "other",
        "g/m^2/s",
        "g/m²/s",
        1.0,
        "Mass flux density of drifting snow.",
    ),
    "72405": _var(
        "Temperature, surface",
        "other",
        "degC",
        "°C",
        1.0,
        "Surface (snow or ground) temperature.",
    ),
    "72431": _var(
        "Cosmic ray neutron",
        "other",
        "count",
        "count",
        1.0,
        "Cosmic-ray neutron count (a soil-moisture and SWE proxy), as counted.",
    ),
    # ── meteorology ──
    "00020": _var(
        "Temperature, air",
        "temp",
        "degC",
        "°C",
        1.0,
        "Air temperature.",
        "Road-weather sites have several series at different mast heights "
        "(see each series' description).",
    ),
    "00052": _var(
        "Relative humidity",
        "rh",
        "%",
        "%",
        1.0,
        "Relative humidity.",
    ),
    "72426": _var(
        "Dew point",
        "other",
        "degC",
        "°C",
        1.0,
        "Dew-point temperature.",
    ),
    "00035": _var(
        "Wind speed",
        "wind_spd",
        "mph",
        "km/h",
        1.609344,
        "Wind speed.",
        "Served in mph; returned in km/h (× 1.609344).",
    ),
    "62625": _var(
        "Wind speed",
        "wind_spd",
        "m/s",
        "km/h",
        3.6,
        "Wind speed, served in m/s.",
        "Returned in km/h (× 3.6).",
    ),
    "61728": _var(
        "Wind gust speed",
        "wind_gust",
        "mph",
        "km/h",
        1.609344,
        "Wind gust speed.",
        "Served in mph; returned in km/h (× 1.609344).",
    ),
    "00036": _var(
        "Wind direction",
        "wind_dir",
        "deg",
        "degrees",
        1.0,
        "Wind direction.",
    ),
    "00025": _var(
        "Air pressure",
        "baro",
        "mmHg",
        "hPa",
        1.33322387415,
        "Barometric pressure, served in mmHg.",
        "Returned in hPa (× 1.333224).",
    ),
    "75969": _var(
        "Air pressure",
        "baro",
        "mbar",
        "hPa",
        1.0,
        "Barometric pressure, served in mbar (= hPa).",
    ),
    "00045": _var(
        "Precipitation",
        "precip",
        "in",
        "mm",
        25.4,
        "Precipitation total per interval.",
        "Served in inches; returned in mm (× 25.4). Only the 'Decumulated' "
        "(per-interval) series and the daily 'Sum' are served; an "
        "instantaneous series can be a cumulative gauge reading.",
        continuous=("Decumulated",),
        daily=("00006",),
    ),
    "72186": _var(
        "Shortwave light, down",
        "solar",
        "W/m^2",
        "W/m²",
        1.0,
        "Incoming shortwave radiation.",
    ),
    "72179": _var(
        "Shortwave solar rad",
        "solar",
        "W/m^2",
        "W/m²",
        1.0,
        "Shortwave solar radiation.",
    ),
    "62608": _var(
        "Solar radiation down",
        "solar",
        "W/m^2",
        "W/m²",
        1.0,
        "Incoming solar radiation, daily mean only.",
        continuous=(),
    ),
    "72185": _var(
        "Shortwave light, up",
        "other",
        "W/m^2",
        "W/m²",
        1.0,
        "Reflected (upwelling) shortwave radiation.",
    ),
    "72175": _var(
        "Longwave radtn, down",
        "other",
        "W/m^2",
        "W/m²",
        1.0,
        "Incoming longwave radiation.",
    ),
    "72174": _var(
        "Longwave radtn, up",
        "other",
        "W/m^2",
        "W/m²",
        1.0,
        "Outgoing longwave radiation.",
    ),
    # ── soil ──
    "74207": _var(
        "Soil moisture",
        "soil_moisture",
        "%",
        "%",
        1.0,
        "Volumetric soil moisture.",
        "Stations have several series at different depths (see each series' "
        "description).",
    ),
    "72181": _var(
        "Moisture content, soil fract",
        "soil_moisture",
        "number",
        "%",
        100.0,
        "Soil moisture, served as a fraction.",
        "Returned in % (× 100).",
    ),
    "72253": _var(
        "Temperature, soil",
        "other",
        "degC",
        "°C",
        1.0,
        "Soil temperature.",
        "Stations have several series at different depths.",
    ),
}

#: ``approval_status`` values; qualifiers follow them in ``flag``.
DATA_FLAGS: dict[str, str] = {
    "Approved": "processing review is complete and the value is final",
    "Provisional": (
        "not yet reviewed and approved; subject to revision (the API's "
        "approval_status field)"
    ),
    "LESSTHAN": "USGS qualifier; the API does not describe its qualifiers",
    "SEASONAL": "USGS qualifier; the API does not describe its qualifiers",
    "ESTIMATED": "USGS qualifier; the API does not describe its qualifiers",
    "UNAVAIL": "USGS qualifier; the API does not describe its qualifiers",
    "EQUIP": "USGS qualifier; the API does not describe its qualifiers",
}

_TYPE_TO_VARS: dict[str, list[str]] = {}
for _code, _info in VARIABLES.items():
    _TYPE_TO_VARS.setdefault(_info["type"], []).append(_code)

_SWE_VARS = frozenset(_TYPE_TO_VARS["swe"])
_SNWD_VARS = frozenset(_TYPE_TO_VARS["snwd"])
_DEFAULT_VARS: list[str] = list(SNOW_PARAMETERS)

#: The intervals :meth:`USGSClient.get_data` serves, by series kind.
_KIND_OF_INTERVAL: dict[str, str] = {
    "instantaneous": "instantaneous",
    "hourly": "instantaneous",
    "daily": "daily",
    "periodic": "periodic",
}


class USGSError(Exception):
    """Raised for USGS Water Data API failures and bad requests."""


# ── Helpers ──────────────────────────────────────────────────────────────────


def normalize_station_id(station_id: Any) -> str:
    """``"390012106455401"`` or ``"USGS-390012106455401"`` → the API's id."""
    text = str(station_id).strip()
    if not text:
        raise ValueError("Empty USGS station id.")
    if "-" in text:
        return text
    return f"{AGENCY_PREFIX}{text}"


def _resolve_variables(variables: list[str] | str | None) -> list[str]:
    """Map parameter codes or standardized types to parameter codes."""
    items = _coerce_list(variables) if variables is not None else []
    if not items:
        return list(_DEFAULT_VARS)
    out: list[str] = []
    for v in items:
        key = v.strip().lower()
        if key in VARIABLES:
            codes = [key]
        elif key in _TYPE_TO_VARS:
            codes = _TYPE_TO_VARS[key]
        else:
            raise USGSError(
                f"Unknown USGS variable {v!r} — expected a parameter code in "
                f"{sorted(VARIABLES)} or a type in {sorted(_TYPE_TO_VARS)}."
            )
        for c in codes:
            if c not in out:
                out.append(c)
    return out


def _check_interval(interval: str) -> str:
    key = str(interval).lower()
    if key not in _KIND_OF_INTERVAL:
        raise USGSError(
            f"Unsupported interval {interval!r} for USGS — expected one of "
            f"{sorted(_KIND_OF_INTERVAL)}."
        )
    return key


def _convert(code: str, raw: Any) -> float | None:
    """Native value → output units, nulling missing and implausible values."""
    value = _to_float(raw)
    if value is None:
        return None
    info = VARIABLES[code]
    value = round(value * info["scale"], 4)
    bounds = _BOUNDS.get(info["type"])
    if bounds is not None and not bounds[0] <= value <= bounds[1]:
        return None
    return value


def _day(stamp: Any) -> str | None:
    text = str(stamp or "").strip()
    return text[:10] if text else None


def _qualifiers(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip().strip("[]")
        return [q.strip(" '\"") for q in text.split(",") if q.strip(" '\"")]
    return [str(q) for q in raw if q not in (None, "")]


def _flag(props: dict) -> str | None:
    parts = [p for p in [props.get("approval_status")] if p]
    parts += _qualifiers(props.get("qualifier"))
    return ";".join(parts) or None


def series_kind(props: dict) -> str | None:
    """``"instantaneous"``, ``"daily"`` or ``None`` for one series' metadata.

    ``None`` means the client does not serve that series: an unknown
    parameter, a computation the variable does not accept (an instantaneous
    precipitation series, a daily sum of snow depth), or a series with no
    values (no ``begin``).
    """
    code = str(props.get("parameter_code") or "")
    info = VARIABLES.get(code)
    if info is None or not props.get("begin"):
        return None
    if props.get("computation_period_identifier") == "Daily":
        return "daily" if props.get("statistic_id") in info["daily"] else None
    if props.get("computation_identifier") in info["continuous"]:
        return "instantaneous"
    return None


def _parse_series(props: dict, kind: str) -> dict:
    """A time-series-metadata row → the client's series dict."""
    code = str(props["parameter_code"])
    stat = props.get("statistic_id")
    return {
        "sensor": str(props["id"]),
        "station_id": str(props["monitoring_location_id"]),
        "variable": code,
        "type": VARIABLES[code]["type"],
        "kind": kind,
        "interval": "daily" if kind == "daily" else "instantaneous",
        "statistic": STATISTICS.get(str(stat), stat) if kind == "daily" else None,
        "statistic_id": stat,
        "computation": props.get("computation_identifier"),
        "units": props.get("unit_of_measure"),
        "begin_date": _day(props.get("begin_utc") or props.get("begin")),
        "end_date": _day(props.get("end_utc") or props.get("end")),
        "primary": props.get("primary") == "Primary",
        "sublocation": props.get("sublocation_identifier"),
        "description": props.get("web_description"),
    }


def _parse_field_series(props: dict) -> dict:
    """A field-measurements-metadata row → the client's series dict."""
    code = str(props["parameter_code"])
    return {
        "sensor": str(props["id"]),
        "station_id": str(props["monitoring_location_id"]),
        "variable": code,
        "type": VARIABLES[code]["type"],
        "kind": "periodic",
        "interval": "periodic",
        "statistic": None,
        "statistic_id": None,
        "computation": props.get("reading_type"),
        "units": _FIELD_UNITS.get(code),
        "begin_date": _day(props.get("begin")),
        "end_date": _day(props.get("end")),
        "primary": props.get("reading_type") == "ReferencePrimary",
        "sublocation": props.get("sublocation_identifier"),
        "description": props.get("parameter_description"),
    }


#: Field-measurement metadata carries no unit; the readings do, and are
#: checked against these.
_FIELD_UNITS: dict[str, str] = {code: VARIABLES[code]["units"] for code in VARIABLES}


def _series_order(series: dict) -> tuple:
    """Primary series first, then the longest-running."""
    return (not series["primary"], series["begin_date"] or "9999")


def _method(snow_codes: set[str], kinds: set[str]) -> str:
    parts = []
    if snow_codes & _SWE_VARS:
        parts.append("automatic SWE sensor")
    if snow_codes & _SNWD_VARS and kinds & {"instantaneous", "daily"}:
        parts.append("automatic snow depth")
    if "periodic" in kinds:
        parts.append("manual snow-depth readings on site visits")
    return "; ".join(parts) or "snow station"


def _windows(begin: str, end: str, days: int) -> list[tuple[str, str]]:
    """Split ``[begin, end]`` into inclusive windows of at most ``days``."""
    out: list[tuple[str, str]] = []
    start = date.fromisoformat(begin)
    last = date.fromisoformat(end)
    while start <= last:
        stop = min(start + timedelta(days=days - 1), last)
        out.append((start.isoformat(), stop.isoformat()))
        start = stop + timedelta(days=1)
    return out


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


# ── Client ───────────────────────────────────────────────────────────────────


class USGSClient:
    """
    Client for the USGS snow stations, through the USGS Water Data OGC APIs.

    No credentials are needed; an API key raises the rate limits (see the
    module docstring).

    Parameters
    ----------
    api_key : str, optional
        A USGS Water Data API key.  Default: the ``usgs`` auth provider
        (``API_USGS_PAT``), and none when that is unset.
    base_url : str
        The OGC API root (``…/ogcapi/v1``).
    timeout, max_retries, backoff : int
        HTTP settings for the shared retry loop.
    session : requests.Session, optional
        Pre-configured session.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        timeout: int = _DEFAULT_TIMEOUT,
        max_retries: int = _DEFAULT_RETRIES,
        backoff: int = _DEFAULT_BACKOFF,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self._api_key = api_key
        self._authorized = False
        self._session = session or requests.Session()
        self._session.headers.update(
            {"User-Agent": "easysnowdata", "Accept": "application/geo+json"}
        )
        self._stations: list[dict] | None = None
        self._series: dict[str, list[dict]] | None = None
        self._all_series: dict[str, list[dict]] | None = None

    # ── HTTP ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _accepts_key(url: str) -> bool:
        parsed = urlparse(url)
        return parsed.scheme == "https" and parsed.hostname == _KEY_HOST

    def _authorize(self) -> None:
        """Put the API key on the session, resolving it on first use.

        The key comes from ``api_key`` if one was passed, otherwise from
        easysnowdata's optional ``usgs`` auth provider (REVAMP_PLAN §5.2: no
        ad-hoc environment reads).  Without one the client runs anonymously.
        It is sent only when ``base_url`` is the Water Data API itself.
        """
        if self._authorized:
            return
        self._authorized = True
        key = self._api_key
        if key is None:
            from easysnowdata import auth  # noqa: PLC0415

            key = auth.get("usgs").ensure()
        if key and self._accepts_key(self.base_url):
            self._session.headers["X-Api-Key"] = key

    def _get(self, url: str, params: dict | None = None) -> dict:
        self._authorize()
        resp = request_with_retries(
            self._session,
            url,
            params=params,
            error_cls=USGSError,
            timeout=self.timeout,
            max_retries=self.max_retries,
            backoff=self.backoff,
        )
        try:
            return resp.json()
        except ValueError as exc:
            raise USGSError(
                f"USGS Water Data API returned non-JSON from {url}: {resp.text[:200]!r}"
            ) from exc

    def _items(self, collection: str, **params: Any) -> list[dict]:
        """Every feature's ``properties`` (plus ``geometry``), all pages."""
        query = {"f": "json", "limit": _PAGE_LIMIT, **params}
        url: str | None = f"{self.base_url}/collections/{collection}/items"
        out: list[dict] = []
        first = True
        while url:
            payload = self._get(url, query if first else None)
            first = False
            if "features" not in payload:
                raise USGSError(
                    f"USGS {collection} answered without features: {str(payload)[:300]}"
                )
            for feature in payload["features"]:
                props = dict(feature.get("properties") or {})
                props.setdefault("id", feature.get("id"))
                if feature.get("geometry"):
                    props["_geometry"] = feature["geometry"]
                out.append(props)
            url = next(
                (
                    link.get("href")
                    for link in payload.get("links") or ()
                    if link.get("rel") == "next"
                ),
                None,
            )
            if url and urlparse(url).hostname != urlparse(self.base_url).hostname:
                raise USGSError(f"USGS next-page link leaves the API host: {url}")
        return out

    # ── Inventory ────────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Find the snow stations and every series at them (cached).

        Requests: one for the snow series, one for the snow field-measurement
        series, then the stations and all their series in batches of 100.
        """
        if self._stations is not None:
            return
        snow = ",".join(SNOW_PARAMETERS)
        ids: set[str] = set()
        for props in self._items(
            "time-series-metadata", parameter_code=snow, skipGeometry="true"
        ):
            if series_kind(props):
                ids.add(str(props["monitoring_location_id"]))
        field: dict[str, list[dict]] = {}
        for props in self._items(
            "field-measurements-metadata", parameter_code=snow, skipGeometry="true"
        ):
            if str(props.get("parameter_code")) in VARIABLES and props.get("begin"):
                sen = _parse_field_series(props)
                field.setdefault(sen["station_id"], []).append(sen)
                ids.add(sen["station_id"])
        if not ids:
            raise USGSError("USGS Water Data API returned no snow series")

        locations: list[dict] = []
        all_series: dict[str, list[dict]] = {}
        served: dict[str, list[dict]] = {}
        for batch in _chunk(sorted(ids), _ID_CHUNK):
            joined = ",".join(batch)
            locations += self._items("monitoring-locations", id=joined)
            for props in self._items(
                "time-series-metadata",
                monitoring_location_id=joined,
                skipGeometry="true",
            ):
                sid = str(props["monitoring_location_id"])
                all_series.setdefault(sid, []).append(props)
                kind = series_kind(props)
                if kind is None:
                    continue
                sen = _parse_series(props, kind)
                if sen["units"] != VARIABLES[sen["variable"]]["units"]:
                    logger.warning(
                        "USGS series %s (%s at %s) is in %r, not %r; skipped.",
                        sen["sensor"],
                        sen["variable"],
                        sid,
                        sen["units"],
                        VARIABLES[sen["variable"]]["units"],
                    )
                    continue
                served.setdefault(sid, []).append(sen)
        for sid, sens in field.items():
            served.setdefault(sid, []).extend(sens)
        for sens in served.values():
            sens.sort(key=_series_order)

        cutoff = (
            date.fromisoformat(_today()) - timedelta(days=_ACTIVE_DAYS)
        ).isoformat()
        stations: list[dict] = []
        for loc in locations:
            sid = str(loc["id"])
            sens = served.get(sid, [])
            snow_sens = [s for s in sens if s["variable"] in SNOW_PARAMETERS]
            if not snow_sens:
                continue
            last = max(
                [
                    _day(p.get("end_utc") or p.get("end")) or ""
                    for p in all_series.get(sid, [])
                ]
                + [s["end_date"] or "" for s in sens]
            )
            stations.append(self._station(loc, sens, snow_sens, last or None, cutoff))
        stations.sort(key=lambda s: s["station_id"])
        self._stations = stations
        self._series = served
        self._all_series = all_series
        logger.info("USGS: %d snow stations", len(stations))

    @staticmethod
    def _station(
        loc: dict,
        sens: list[dict],
        snow_sens: list[dict],
        last: str | None,
        cutoff: str,
    ) -> dict:
        sid = str(loc["id"])
        coords = (loc.get("_geometry") or {}).get("coordinates") or [None, None]
        altitude = _to_float(loc.get("altitude"))
        snow_codes = {s["variable"] for s in snow_sens}
        kinds = {s["kind"] for s in snow_sens}
        daily_types = {s["type"] for s in snow_sens if s["kind"] == "daily"}
        sub_daily_types = {s["type"] for s in snow_sens if s["kind"] == "instantaneous"}
        begins = [s["begin_date"] for s in snow_sens if s["begin_date"]]
        ends = [s["end_date"] for s in snow_sens if s["end_date"]]
        agency = loc.get("agency_code")
        return {
            "station_id": sid,
            "name": loc.get("monitoring_location_name"),
            "latitude": _to_float(coords[1]),
            "longitude": _to_float(coords[0]),
            # USGS altitudes are in feet above the stated vertical datum
            "elevation_m": None if altitude is None else round(altitude * 0.3048, 1),
            "altitude_ft": altitude,
            "vertical_datum": loc.get("vertical_datum"),
            "status": "Active" if last and last >= cutoff else "Inactive",
            "network": "USGS",
            "network_code": "USGS",
            "agency_code": agency,
            "operator": "U.S. Geological Survey" if agency == "USGS" else None,
            "data_provider": "USGS Water Data APIs",
            "state": _STATE_POSTAL.get(str(loc.get("state_code") or "")),
            "state_name": loc.get("state_name"),
            "county": loc.get("county_name"),
            "huc": loc.get("hydrologic_unit_code"),
            "site_type": loc.get("site_type"),
            "time_zone": loc.get("time_zone_abbreviation"),
            "uses_dst": loc.get("uses_daylight_savings") == "Y",
            "measurement_method": _method(snow_codes, kinds),
            "has_swe": bool(snow_codes & _SWE_VARS),
            "has_snwd": bool(snow_codes & _SNWD_VARS),
            "has_daily_swe": "swe" in daily_types,
            "has_daily_snwd": "snwd" in daily_types,
            "has_hourly_swe": "swe" in sub_daily_types,
            "has_hourly_snwd": "snwd" in sub_daily_types,
            "has_periodic_snwd": "periodic" in kinds,
            "is_snow_station": True,
            "snow_variables": sorted(snow_codes),
            "snow_sensors": [s["sensor"] for s in snow_sens],
            "n_series": len(sens),
            "begin_date": min(begins) if begins else None,
            "end_date": max(ends) if ends else None,
            "last_reading": last,
            "station_url": STATION_URL.format(sid.removeprefix(AGENCY_PREFIX)),
        }

    # ── Public API — stations ────────────────────────────────────────────────

    def get_all_stations(
        self,
        active_only: bool = False,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> list[dict]:
        """
        Every USGS monitoring location with a served SWE or snow-depth series.

        Parameters
        ----------
        active_only : bool
            Keep stations with a value (any series) from the last 90 days.
        bbox : tuple, optional
            ``(min_lon, min_lat, max_lon, max_lat)``.

        Returns
        -------
        list[dict]
            ``station_id`` (``"USGS-390012106455401"``), ``name``,
            ``latitude``, ``longitude``, ``elevation_m`` (from
            ``altitude_ft``), ``vertical_datum``, ``status``, ``network`` and
            ``network_code`` (``"USGS"``), ``agency_code``, ``operator``,
            ``data_provider``, ``state`` (postal), ``state_name``,
            ``county``, ``huc``, ``site_type``, ``time_zone``, ``uses_dst``,
            ``measurement_method``, ``has_swe``, ``has_snwd``,
            ``has_daily_swe``, ``has_daily_snwd`` (USGS daily values),
            ``has_hourly_swe``, ``has_hourly_snwd`` (continuous series),
            ``has_periodic_snwd`` (field measurements),
            ``is_snow_station``, ``snow_variables`` (parameter codes),
            ``snow_sensors`` (series ids), ``n_series``, ``begin_date`` /
            ``end_date`` (of the snow series), ``last_reading`` (of any
            series) and ``station_url``.

        Raises
        ------
        USGSError
            If the API cannot be reached or finds no snow series.
        """
        self._load()
        assert self._stations is not None
        out = [dict(s) for s in self._stations]
        if active_only:
            out = [s for s in out if s["status"] == "Active"]
        return _filter_by_bbox(out, bbox)

    def get_series(self, station_id: str) -> list[dict]:
        """
        The series this client serves at a station, in order of preference.

        Returns
        -------
        list[dict]
            ``sensor`` (series id), ``station_id``, ``variable`` (parameter
            code), ``type``, ``kind`` / ``interval``, ``statistic``,
            ``statistic_id``, ``computation``, ``units`` (native),
            ``begin_date``, ``end_date``, ``primary``, ``sublocation``,
            ``description``.
        """
        self._load()
        assert self._series is not None
        sid = normalize_station_id(station_id)
        return [dict(s) for s in self._series.get(sid, [])]

    def get_metadata(self, station_id: str) -> dict:
        """
        Station metadata plus ``data_variables`` and ``series``.

        Parameters
        ----------
        station_id : str
            ``"USGS-390012106455401"`` or the bare number.

        Returns
        -------
        dict
            The station dict plus ``data_variables`` (one entry per served
            series: ``name`` (parameter code), ``sensor``, ``native_name``,
            ``type``, ``units`` (native), ``output_units``, ``interval``
            (the intervals it can be asked for), ``statistic``,
            ``description``, ``notes``, ``begin_date``, ``end_date``,
            ``n_obs`` (``None``: the API does not say)) and ``series``
            (every time series at the station, served or not, as
            ``time-series-metadata`` gives it).

        Raises
        ------
        USGSError
            If the station is not one of the snow stations.
        """
        sid = normalize_station_id(station_id)
        match = [s for s in self.get_all_stations() if s["station_id"] == sid]
        if not match:
            raise USGSError(f"Station {sid!r} is not a USGS snow station")
        assert self._all_series is not None
        sta = match[0]
        intervals = {
            "instantaneous": ["instantaneous", "hourly"],
            "daily": ["daily"],
            "periodic": ["periodic"],
        }
        sta["data_variables"] = [
            {
                "name": s["variable"],
                "sensor": s["sensor"],
                "native_name": VARIABLES[s["variable"]]["name"],
                "type": s["type"],
                "units": s["units"],
                "output_units": VARIABLES[s["variable"]]["output_units"],
                "interval": intervals[s["kind"]],
                "statistic": s["statistic"],
                "description": " — ".join(
                    p for p in (s["sublocation"], s["description"]) if p
                )
                or None,
                "notes": VARIABLES[s["variable"]]["notes"],
                "begin_date": s["begin_date"],
                "end_date": s["end_date"],
                "n_obs": None,
            }
            for s in self.get_series(sid)
        ]
        sta["series"] = [
            {k: v for k, v in p.items() if k not in ("thresholds", "_geometry")}
            for p in self._all_series.get(sid, [])
        ]
        return sta

    # ── Public API — data ────────────────────────────────────────────────────

    def get_data(
        self,
        station_ids: list[str] | str | None = None,
        variables: list[str] | str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        begin_date: str | date | None = None,
        end_date: str | date | None = None,
        interval: str = "daily",
        include_flags: bool = False,
        sensors: list[str] | str | None = None,
    ) -> list[dict]:
        """
        Station data as flat records, one per series and time step.

        Parameters
        ----------
        station_ids : list[str] or str or None
            Station ids (``"USGS-390012106455401"`` or the bare number).
            Required unless ``bbox`` is given.
        variables : list[str] or str or None
            Parameter codes (``"72341"``, ``"72189"``, ``"00020"``, … — see
            :data:`VARIABLES`) or types (``"swe"``, ``"snwd"``,
            ``"density"``, ``"temp"``, …).  ``None`` = the snow variables
            (``swe`` + ``snwd``).
        bbox : tuple, optional
            ``(min_lon, min_lat, max_lon, max_lat)``; selects snow stations.
        begin_date, end_date : str or date, optional
            Inclusive ``YYYY-MM-DD`` bounds: UTC days for sub-daily and
            periodic data, USGS's own dates for daily values.  Default: each
            series' first value to today.
        interval : str
            ``"daily"`` (default; USGS daily values, which most snow
            stations do not have), ``"hourly"`` (values stamped on the
            hour), ``"instantaneous"`` (every value) or ``"periodic"``
            (field measurements).
        include_flags : bool
            Add ``flag``: approval status and qualifiers, ``;``-joined.
        sensors : list[str] or str, optional
            Keep only these series ids (``time_series_id``, or the field
            series id for periodic data).

        Returns
        -------
        list[dict]
            ``{station_id, date, variable, type, value, units, interval,
            sensor, approval_status}`` plus ``datetime`` (sub-daily and
            periodic), ``statistic`` (daily) and ``flag``.  Ordered by
            station, variable, series (primary first) and time.

        Raises
        ------
        ValueError
            If neither ``station_ids`` nor ``bbox`` is given.
        USGSError
            On an unknown variable, station or series, an unsupported
            interval, a unit the client does not expect, or an API error.

        Example
        -------
        >>> client = USGSClient()
        >>> recs = client.get_data(
        ...     "USGS-390012106455401", variables="swe", interval="hourly",
        ...     begin_date="2025-01-01", end_date="2025-01-31",
        ... )
        >>> recs[0]["units"], recs[0]["interval"]
        ('cm', 'hourly')
        """
        interval = _check_interval(interval)
        codes = _resolve_variables(variables)
        if station_ids is not None:
            ids = [normalize_station_id(s) for s in _coerce_list(station_ids)]
        elif bbox is not None:
            ids = None
        else:
            raise ValueError("Provide station_ids or bbox.")
        begin = _date_str(begin_date) if begin_date else None
        end = _date_str(end_date) if end_date else _today()
        if begin and begin > end:
            raise ValueError(f"begin_date {begin} is after end_date {end}.")
        if ids is None:
            ids = [s["station_id"] for s in self.get_all_stations(bbox=bbox)]
        self._load()
        assert self._series is not None and self._stations is not None
        known = {s["station_id"] for s in self._stations}
        unknown = [sid for sid in ids if sid not in known]
        if unknown:
            raise USGSError(f"Station(s) {unknown} are not USGS snow stations")
        wanted = {s.strip() for s in _coerce_list(sensors)} if sensors else None
        if wanted:
            have = {s["sensor"] for sid in ids for s in self._series.get(sid, [])}
            if wanted - have:
                raise USGSError(
                    f"Series {sorted(wanted - have)} not at station(s) {ids}"
                )
        kind = _KIND_OF_INTERVAL[interval]
        chosen: list[tuple[dict, str, str]] = []
        for sid in ids:
            for code in codes:
                for sen in self._series.get(sid, []):
                    if sen["variable"] != code or sen["kind"] != kind:
                        continue
                    if wanted and sen["sensor"] not in wanted:
                        continue
                    lo = max(begin or "", sen["begin_date"] or "")
                    hi = min(end, sen["end_date"] or end)
                    if lo and lo <= hi:
                        chosen.append((sen, lo, hi))
        if not chosen:
            return []
        if kind == "instantaneous":
            rows = self._fetch_continuous(chosen)
        elif kind == "daily":
            rows = self._fetch_daily(chosen)
        else:
            rows = self._fetch_field(chosen)
        records: list[dict] = []
        for sen, _lo, _hi in chosen:
            for props in sorted(rows.get(sen["sensor"], ()), key=_row_time):
                rec = self._record(sen, props, interval, include_flags)
                if rec is not None:
                    records.append(rec)
        return records

    def _fetch_continuous(
        self, chosen: list[tuple[dict, str, str]]
    ) -> dict[str, list[dict]]:
        lo = min(c[1] for c in chosen)
        hi = max(c[2] for c in chosen)
        rows: dict[str, list[dict]] = {}
        for w_lo, w_hi in _windows(lo, hi, _CONTINUOUS_WINDOW_DAYS):
            sensors = sorted(
                {
                    sen["sensor"]
                    for sen, s_lo, s_hi in chosen
                    if s_lo <= w_hi and s_hi >= w_lo
                }
            )
            for batch in _chunk(sensors, _ID_CHUNK):
                for props in self._items(
                    "continuous",
                    time_series_id=",".join(batch),
                    time=f"{w_lo}T00:00:00Z/{w_hi}T23:59:59Z",
                    skipGeometry="true",
                ):
                    rows.setdefault(str(props.get("time_series_id")), []).append(props)
        return rows

    def _fetch_daily(
        self, chosen: list[tuple[dict, str, str]]
    ) -> dict[str, list[dict]]:
        lo = min(c[1] for c in chosen)
        hi = max(c[2] for c in chosen)
        rows: dict[str, list[dict]] = {}
        for batch in _chunk(sorted({sen["sensor"] for sen, _, _ in chosen}), _ID_CHUNK):
            for props in self._items(
                "daily",
                time_series_id=",".join(batch),
                time=f"{lo}/{hi}",
                skipGeometry="true",
            ):
                rows.setdefault(str(props.get("time_series_id")), []).append(props)
        return rows

    def _fetch_field(
        self, chosen: list[tuple[dict, str, str]]
    ) -> dict[str, list[dict]]:
        lo = min(c[1] for c in chosen)
        hi = max(c[2] for c in chosen)
        stations = sorted({sen["station_id"] for sen, _, _ in chosen})
        params = sorted({sen["variable"] for sen, _, _ in chosen})
        wanted = {sen["sensor"] for sen, _, _ in chosen}
        rows: dict[str, list[dict]] = {}
        for batch in _chunk(stations, _ID_CHUNK):
            for props in self._items(
                "field-measurements",
                monitoring_location_id=",".join(batch),
                parameter_code=",".join(params),
                time=f"{lo}/{hi}",
                skipGeometry="true",
            ):
                sensor = str(props.get("field_measurements_series_id"))
                if sensor in wanted:
                    rows.setdefault(sensor, []).append(props)
        return rows

    def _record(
        self, sen: dict, props: dict, interval: str, flags: bool
    ) -> dict | None:
        stamp = str(props.get("time") or "").strip()
        if not stamp:
            return None
        code = sen["variable"]
        info = VARIABLES[code]
        units = props.get("unit_of_measure")
        if units and units != info["units"]:
            raise USGSError(
                f"USGS series {sen['sensor']} ({code} at {sen['station_id']}) "
                f"came back in {units!r}, not {info['units']!r}; refusing to "
                "convert it."
            )
        rec: dict[str, Any] = {"station_id": sen["station_id"], "date": stamp[:10]}
        if sen["kind"] == "instantaneous":
            if interval == "hourly" and stamp[13:19] != ":00:00":
                return None
            rec["datetime"] = stamp
        elif sen["kind"] == "periodic":
            tod = str(props.get("time_of_day") or "").strip()
            if tod:
                rec["datetime"] = f"{stamp[:10]}T{tod}"
        rec.update(
            {
                "variable": code,
                "type": info["type"],
                "value": _convert(code, props.get("value")),
                "units": info["output_units"],
                "interval": interval,
                "sensor": sen["sensor"],
                "approval_status": props.get("approval_status"),
            }
        )
        if sen["kind"] == "daily":
            rec["statistic"] = sen["statistic"]
        if flags:
            rec["flag"] = _flag(props)
        return rec


def _row_time(props: dict) -> str:
    return f"{props.get('time') or ''}{props.get('time_of_day') or ''}"
