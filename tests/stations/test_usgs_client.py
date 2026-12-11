"""
Tests for USGSClient.

Offline tests replay trimmed copies of real USGS Water Data API v1 responses
(``fixtures/usgs/responses.json``, captured 2026-12-11 for four stations:
Taylor Pass CO, Biscuit Brook NY, Cambridge Reservoir MA and a closed New
Mexico precipitation site; ``thresholds`` dropped, and only some of the
non-snow series kept) through a stub session.  ``live`` tests hit the real API
(no credentials; ``API_USGS_PAT`` is used when set).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from easysnowdata import auth
from easysnowdata.stations.clients._common import INTERVALS, TYPES
from easysnowdata.stations.clients.usgs import USGSClient, USGSError
from easysnowdata.stations.clients.usgs import usgs_client as us
from easysnowdata.stations.networks import canonical_units
from tests.stations.conftest import RECORD_KEYS

FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "usgs" / "responses.json").read_text()
)

TAYLOR = "USGS-390012106455401"
BISCUIT = "USGS-415937074301201"
CAMBRIDGE = "USGS-422518071162501"
TIJERAS = "USGS-350434106230501"
TAYLOR_SWE = "04d3906f4f6d42c086457a8ff8755431"
CAMBRIDGE_DAILY = "985bef423128420b969cc7178d42a4e1"
CAMBRIDGE_FIELD = "7170d925-d63b-4dc6-a5ea-900b04f2aea9"


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.ok = status < 400
        self.headers = {}
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class _StubSession:
    """Routes by collection and query; records every call."""

    def __init__(self, fixtures=None):
        self.headers = {}
        self.calls = []
        self.fixtures = fixtures or copy.deepcopy(FIXTURES)

    def request(self, method, url, params=None, timeout=None):
        params = dict(params or {})
        self.calls.append((url, params))
        if "cursor=2" in url:
            return _Resp(self.fixtures["next_page"])
        collection = url.rstrip("/").split("/")[-2]
        if collection == "time-series-metadata":
            if "parameter_code" in params:
                return _Resp(self.fixtures["snow_series"])
            return _Resp(self.fixtures["station_series"])
        if collection == "field-measurements-metadata":
            return _Resp(self.fixtures["snow_field_series"])
        if collection == "monitoring-locations":
            return _Resp(self.fixtures["locations"])
        if collection in ("continuous", "daily"):
            wanted = set(params["time_series_id"].split(","))
            payload = copy.deepcopy(self.fixtures[collection])
            payload["features"] = [
                f
                for f in payload["features"]
                if f["properties"]["time_series_id"] in wanted
            ]
            return _Resp(payload)
        if collection == "field-measurements":
            return _Resp(self.fixtures["field"])
        return _Resp({"code": "NotFound", "description": "no such route"}, 404)

    def data_calls(self, collection):
        return [p for u, p in self.calls if f"/{collection}/items" in u]


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(us, "_today", lambda: "2026-12-11")
    monkeypatch.delenv("API_USGS_PAT", raising=False)
    return _StubSession()


@pytest.fixture
def client(session):
    return USGSClient(session=session)


def _continuous_row(time, value, qualifier=None, series=TAYLOR_SWE, units="mm"):
    return {
        "type": "Feature",
        "id": time,
        "geometry": None,
        "properties": {
            "approval_status": "Provisional",
            "monitoring_location_id": TAYLOR,
            "parameter_code": "72341",
            "qualifier": qualifier,
            "statistic_id": "00011",
            "time": time,
            "time_series_id": series,
            "unit_of_measure": units,
            "value": value,
        },
    }


# ── Registry ─────────────────────────────────────────────────────────────────


def test_registry_follows_the_contract():
    for code, info in us.VARIABLES.items():
        assert info["type"] in TYPES, code
        if info["type"] != "other":
            assert info["output_units"] == canonical_units(info["type"]), code
        assert info["description"], code
    for code in us.SNOW_PARAMETERS:
        assert us.VARIABLES[code]["type"] in ("swe", "snwd")
        assert us.VARIABLES[code]["output_units"] == "cm"
    # A daily sum of snow is never served as snow on the ground
    assert "81026" not in us.VARIABLES
    assert "00006" not in us.VARIABLES["82300"]["daily"]
    # Precipitation only from per-interval and daily-total series
    assert us.VARIABLES["00045"]["continuous"] == ("Decumulated",)
    assert us.VARIABLES["00045"]["daily"] == ("00006",)
    assert {"Approved", "Provisional"} <= set(us.DATA_FLAGS)
    assert set(us._KIND_OF_INTERVAL) <= INTERVALS


def test_resolve_variables():
    assert us._resolve_variables(None) == list(us.SNOW_PARAMETERS)
    assert us._resolve_variables("swe") == ["72341"]
    assert us._resolve_variables(["snwd"]) == ["72189", "72198", "82300"]
    assert us._resolve_variables(["72392", "density"]) == ["72392"]
    assert us._resolve_variables("WIND_SPD") == ["00035", "62625"]
    with pytest.raises(USGSError, match="Unknown USGS variable"):
        us._resolve_variables("bogus")


def test_convert_scales_and_bounds():
    assert us._convert("72341", "109.3") == pytest.approx(10.93)  # mm → cm
    assert us._convert("72189", "0.369") == pytest.approx(36.9)  # m → cm
    assert us._convert("72198", "1.05") == pytest.approx(32.004)  # ft → cm
    assert us._convert("82300", "22.5") == pytest.approx(57.15)  # in → cm
    assert us._convert("72392", "300") == pytest.approx(30.0)  # kg/m³ → %
    assert us._convert("00035", "10") == pytest.approx(16.0934)  # mph → km/h
    assert us._convert("00025", "484") == pytest.approx(645.2804, abs=1e-3)
    assert us._convert("00045", "0.1") == pytest.approx(2.54)  # in → mm
    assert us._convert("72181", "0.25") == pytest.approx(25.0)  # fraction → %
    assert us._convert("00020", "-12.5") == pytest.approx(-12.5)
    assert us._convert("72341", None) is None
    assert us._convert("72341", "-5") is None  # below 0
    assert us._convert("72189", "16") is None  # 1,600 cm, above 15 m
    assert us._convert("00020", "-80") is None
    assert us._convert("72393", "-3") == pytest.approx(-3.0)  # `other`: no bound


def test_normalize_station_id():
    assert us.normalize_station_id("390012106455401") == TAYLOR
    assert us.normalize_station_id(f" {TAYLOR} ") == TAYLOR
    with pytest.raises(ValueError):
        us.normalize_station_id(" ")


def test_series_kind_serves_only_what_the_variable_accepts():
    props = {"parameter_code": "72341", "begin": "2023-12-11"}
    assert us.series_kind({**props, "computation_identifier": "Instantaneous"}) == (
        "instantaneous"
    )
    daily = {"computation_period_identifier": "Daily"}
    assert us.series_kind({**props, **daily, "statistic_id": "00003"}) == "daily"
    depth = {"parameter_code": "82300", "begin": "2005-01-01", **daily}
    assert us.series_kind({**depth, "statistic_id": "00006"}) is None  # a sum
    precip = {"parameter_code": "00045", "begin": "2016-11-13"}
    assert us.series_kind({**precip, "computation_identifier": "Instantaneous"}) is None
    assert us.series_kind({**precip, "computation_identifier": "Decumulated"}) == (
        "instantaneous"
    )
    # No values yet, or a parameter the client does not serve
    assert us.series_kind({"parameter_code": "72341", "begin": None}) is None
    assert us.series_kind({"parameter_code": "00060", "begin": "2020-01-01"}) is None


def test_flag_joins_approval_and_qualifiers():
    assert us._flag({"approval_status": "Provisional", "qualifier": None}) == (
        "Provisional"
    )
    assert (
        us._flag(
            {"approval_status": "Provisional", "qualifier": ["LESSTHAN", "SEASONAL"]}
        )
        == "Provisional;LESSTHAN;SEASONAL"
    )
    # A string form, should the API send one
    assert us._flag({"approval_status": "Approved", "qualifier": "['EQUIP']"}) == (
        "Approved;EQUIP"
    )
    assert us._flag({}) is None


# ── Stations ─────────────────────────────────────────────────────────────────


def test_constructor_is_network_free(session):
    USGSClient(session=session)
    assert session.calls == []


def test_get_all_stations(client, session):
    stations = {s["station_id"]: s for s in client.get_all_stations()}
    # Tijeras' only served snow series is instantaneous; its daily *sum* of
    # snow depth is not served but the station still is
    assert set(stations) == {TAYLOR, BISCUIT, CAMBRIDGE, TIJERAS}
    taylor = stations[TAYLOR]
    assert taylor["name"] == "TAYLOR PASS METEOROLOGICAL STATION, CO"
    assert taylor["latitude"] == pytest.approx(39.00335, abs=1e-4)
    assert taylor["longitude"] == pytest.approx(-106.76503, abs=1e-4)
    assert taylor["altitude_ft"] == 12210.0
    assert taylor["elevation_m"] == pytest.approx(3721.6)  # 12,210 ft
    assert taylor["state"] == "CO" and taylor["state_name"] == "Colorado"
    assert taylor["network_code"] == "USGS"
    assert taylor["operator"] == "U.S. Geological Survey"
    assert taylor["status"] == "Active"
    assert taylor["has_swe"] and taylor["has_snwd"]
    assert taylor["has_hourly_swe"] and taylor["has_hourly_snwd"]
    assert not taylor["has_daily_swe"] and not taylor["has_daily_snwd"]
    assert taylor["snow_variables"] == ["72189", "72341"]
    assert taylor["station_url"] == (
        "https://waterdata.usgs.gov/monitoring-location/390012106455401/"
    )
    assert stations[BISCUIT]["snow_sensors"] == [
        "3e8ad5bc06c24a569eb66c56aa954120",
        "ce509ce308ca4a03af6b9255b107a782",
    ]
    cambridge = stations[CAMBRIDGE]
    assert cambridge["has_daily_snwd"] and cambridge["has_periodic_snwd"]
    assert not cambridge["has_swe"]
    assert stations[TIJERAS]["status"] == "Inactive"  # ended 2017
    # Four requests: snow series, field series, locations, station series —
    # and nothing more on a second call
    assert len(session.calls) == 4
    client.get_all_stations()
    assert len(session.calls) == 4


def test_get_all_stations_filters(client):
    assert {s["station_id"] for s in client.get_all_stations(active_only=True)} == {
        TAYLOR,
        BISCUIT,
        CAMBRIDGE,
    }
    colorado = client.get_all_stations(bbox=(-109.1, 36.9, -102.0, 41.0))
    assert [s["station_id"] for s in colorado] == [TAYLOR]


def test_api_errors_and_an_empty_answer_raise(session):
    session.fixtures["snow_series"]["features"] = []
    session.fixtures["snow_field_series"]["features"] = []
    with pytest.raises(USGSError, match="no snow series"):
        USGSClient(session=session).get_all_stations()
    session.fixtures["snow_series"] = {"code": "Oops", "description": "broken"}
    with pytest.raises(USGSError, match="without features"):
        USGSClient(session=session).get_all_stations()


def test_get_metadata(client):
    meta = client.get_metadata("390012106455401")
    assert meta["station_id"] == TAYLOR
    by_name = {}
    for var in meta["data_variables"]:
        by_name.setdefault(var["name"], []).append(var)
    assert set(by_name) == {"72341", "72189", "00020", "72392", "74207"}
    swe = by_name["72341"][0]
    assert swe["sensor"] == TAYLOR_SWE
    assert swe["type"] == "swe" and swe["units"] == "mm"
    assert swe["output_units"] == "cm"
    assert swe["interval"] == ["instantaneous", "hourly"]
    assert swe["begin_date"] == "2023-12-11"
    assert len(by_name["74207"]) == 2  # two soil-moisture depths
    assert all("thresholds" not in s for s in meta["series"])
    # `series` lists every series, served or not: Tijeras' daily sum of snow
    # depth is listed there but is not a data variable
    tijeras = client.get_metadata(TIJERAS)
    assert {s["computation_identifier"] for s in tijeras["series"]} == {
        "Sum",
        "Instantaneous",
    }
    assert [v["interval"] for v in tijeras["data_variables"]] == [
        ["instantaneous", "hourly"]
    ]
    with pytest.raises(USGSError, match="not a USGS snow station"):
        client.get_metadata("USGS-09999999")


# ── Data ─────────────────────────────────────────────────────────────────────


def test_get_data_hourly_records(client, session):
    recs = client.get_data(
        TAYLOR,
        variables="swe",
        interval="hourly",
        begin_date="2025-01-01",
        end_date="2025-01-01",
        include_flags=True,
    )
    assert [r["datetime"] for r in recs] == [
        "2025-01-01T00:00:00+00:00",
        "2025-01-01T01:00:00+00:00",
        "2025-01-01T02:00:00+00:00",
    ]
    first = recs[0]
    assert RECORD_KEYS <= set(first)
    assert first["value"] == pytest.approx(10.93)  # 109.3 mm
    assert first["units"] == "cm" and first["type"] == "swe"
    assert first["variable"] == "72341" and first["sensor"] == TAYLOR_SWE
    assert first["interval"] == "hourly" and first["date"] == "2025-01-01"
    assert first["approval_status"] == "Provisional"
    assert first["flag"] == "Provisional"
    call = session.data_calls("continuous")[-1]
    assert call["time_series_id"] == TAYLOR_SWE
    assert call["time"] == "2025-01-01T00:00:00Z/2025-01-01T23:59:59Z"
    assert call["limit"] == 50_000


def test_hourly_keeps_the_values_on_the_hour(session):
    session.fixtures["continuous"]["features"] = [
        _continuous_row("2025-01-01T00:00:00+00:00", "100.0"),
        _continuous_row("2025-01-01T00:30:00+00:00", "101.0", ["ESTIMATED"]),
        _continuous_row("2025-01-01T01:00:00+00:00", None),
        _continuous_row("2025-01-01T02:00:00+00:00", "-4.0", ["LESSTHAN"]),
    ]
    client = USGSClient(session=session)
    hourly = client.get_data(
        TAYLOR, "swe", interval="hourly", begin_date="2025-01-01", end_date="2025-01-01"
    )
    assert [r["value"] for r in hourly] == [10.0, None, None]
    every = client.get_data(
        TAYLOR,
        "swe",
        interval="instantaneous",
        begin_date="2025-01-01",
        end_date="2025-01-01",
        include_flags=True,
    )
    assert [r["flag"] for r in every] == [
        "Provisional",
        "Provisional;ESTIMATED",
        "Provisional",
        "Provisional;LESSTHAN",
    ]
    assert {r["interval"] for r in every} == {"instantaneous"}


def test_a_unit_the_client_does_not_expect_raises(session):
    session.fixtures["continuous"]["features"] = [
        _continuous_row("2025-01-01T00:00:00+00:00", "4.3", units="in")
    ]
    with pytest.raises(USGSError, match="refusing to convert"):
        USGSClient(session=session).get_data(
            TAYLOR, "swe", interval="hourly", begin_date="2025-01-01"
        )


def test_get_data_daily_carries_the_statistic(client, session):
    recs = client.get_data(
        CAMBRIDGE, begin_date="2026-02-01", end_date="2026-02-03", interval="daily"
    )
    assert [r["date"] for r in recs] == ["2026-02-01", "2026-02-02", "2026-02-03"]
    assert all("datetime" not in r for r in recs)
    assert recs[0]["value"] == pytest.approx(33.2232)  # 1.09 ft
    assert recs[0]["statistic"] == "max" and recs[0]["sensor"] == CAMBRIDGE_DAILY
    assert session.data_calls("daily")[-1]["time"] == "2026-02-01/2026-02-03"
    # Taylor Pass has no daily values: nothing is asked for, nothing returned
    before = len(session.calls)
    assert client.get_data(TAYLOR, interval="daily") == []
    assert len(session.calls) == before


def test_get_data_periodic_reads_field_measurements(client, session):
    recs = client.get_data(CAMBRIDGE, interval="periodic")
    assert len(recs) == 1
    rec = recs[0]
    assert rec["sensor"] == CAMBRIDGE_FIELD and rec["variable"] == "82300"
    assert rec["date"] == "2026-03-02"
    assert rec["datetime"] == "2026-03-02T21:10:00+00:00"
    assert rec["value"] == pytest.approx(57.15) and rec["units"] == "cm"
    call = session.data_calls("field-measurements")[-1]
    assert call["monitoring_location_id"] == CAMBRIDGE
    assert call["time"] == "2026-03-02/2026-03-02"  # clipped to the series


def test_get_data_splits_long_requests_into_windows(client, session):
    client.get_data(TAYLOR, variables="swe", interval="hourly")
    times = [c["time"] for c in session.data_calls("continuous")]
    # The series' own record (2023-12-11 to 2026-12-10) in windows of at
    # most 1,000 days
    assert times == [
        "2023-12-11T00:00:00Z/2026-09-05T23:59:59Z",
        "2026-09-06T00:00:00Z/2026-12-10T23:59:59Z",
    ]


def test_get_data_follows_next_links(session):
    page_two = copy.deepcopy(session.fixtures["continuous"])
    page_two["features"] = [_continuous_row("2025-01-01T03:00:00+00:00", "120.0")]
    page_two["links"] = []
    session.fixtures["next_page"] = page_two
    session.fixtures["continuous"]["links"] = [
        {"rel": "next", "href": f"{us.BASE_URL}/collections/continuous/items?cursor=2"}
    ]
    client = USGSClient(session=session)
    recs = client.get_data(
        TAYLOR, "swe", interval="hourly", begin_date="2025-01-01", end_date="2025-01-01"
    )
    assert len(recs) == 4 and recs[-1]["value"] == pytest.approx(12.0)


def test_a_next_link_to_another_host_is_refused(session):
    session.fixtures["continuous"]["links"] = [
        {"rel": "next", "href": "https://elsewhere.example/items?cursor=2"}
    ]
    with pytest.raises(USGSError, match="leaves the API host"):
        USGSClient(session=session).get_data(
            TAYLOR, "swe", interval="hourly", begin_date="2025-01-01"
        )


def test_get_data_sensor_filter_order_and_bbox(client, session):
    session.fixtures["continuous"]["features"] = [
        _continuous_row("2025-02-01T00:00:00+00:00", "50.0", series=sensor)
        for sensor in (
            "ce509ce308ca4a03af6b9255b107a782",
            "3e8ad5bc06c24a569eb66c56aa954120",
        )
    ]
    recs = client.get_data(BISCUIT, "swe", interval="hourly", begin_date="2025-02-01")
    # Both series, in the station's own order (the primary, longer one first)
    assert [r["sensor"] for r in recs] == [
        "3e8ad5bc06c24a569eb66c56aa954120",
        "ce509ce308ca4a03af6b9255b107a782",
    ]
    one = client.get_data(
        BISCUIT,
        "swe",
        interval="hourly",
        begin_date="2025-02-01",
        sensors="ce509ce308ca4a03af6b9255b107a782",
    )
    assert [r["sensor"] for r in one] == ["ce509ce308ca4a03af6b9255b107a782"]
    with pytest.raises(USGSError, match="not at station"):
        client.get_data(BISCUIT, "swe", interval="hourly", sensors="nope")
    near = client.get_data(
        bbox=(-74.6, 41.9, -74.4, 42.1), variables="swe", interval="hourly",
        begin_date="2025-02-01",
    )  # fmt: skip
    assert {r["station_id"] for r in near} == {BISCUIT}


def test_get_data_errors_raise_before_any_request(session):
    client = USGSClient(session=session)
    with pytest.raises(USGSError, match="Unsupported interval"):
        client.get_data(TAYLOR, interval="monthly")
    with pytest.raises(USGSError, match="Unknown USGS variable"):
        client.get_data(TAYLOR, variables="bogus")
    with pytest.raises(ValueError):
        client.get_data()
    with pytest.raises(ValueError, match="after"):
        client.get_data(TAYLOR, begin_date="2025-02-01", end_date="2025-01-01")
    assert session.calls == []
    with pytest.raises(USGSError, match="not USGS snow stations"):
        client.get_data("USGS-09999999")


# ── API key ──────────────────────────────────────────────────────────────────


def test_api_key_is_sent_only_to_the_water_data_api(session, monkeypatch):
    monkeypatch.setenv("API_USGS_PAT", "secret")
    client = USGSClient(session=session)
    client.get_all_stations()
    assert session.headers["X-Api-Key"] == "secret"

    other = _StubSession()
    USGSClient(session=other, base_url="https://mirror.example/ogcapi/v1")._get(
        "https://mirror.example/ogcapi/v1/collections/monitoring-locations/items"
    )
    assert "X-Api-Key" not in other.headers


def test_no_key_runs_anonymously(session):
    USGSClient(session=session).get_all_stations()
    assert "X-Api-Key" not in session.headers
    passed = _StubSession()
    USGSClient(session=passed, api_key="given").get_all_stations()
    assert passed.headers["X-Api-Key"] == "given"


def test_usgs_provider_is_optional(monkeypatch):
    provider = auth.get("usgs")
    monkeypatch.delenv("API_USGS_PAT", raising=False)
    assert provider.optional
    assert provider.detect().how == "anonymous"
    assert provider.ensure() is None and provider.headers() == {}
    monkeypatch.setenv("API_USGS_PAT", " key ")
    assert provider.detect().how == "env:API_USGS_PAT"
    assert provider.headers() == {"X-Api-Key": "key"}
    with provider.env() as options:
        assert options == {"headers": {"X-Api-Key": "key"}}


# ── Live ─────────────────────────────────────────────────────────────────────


@pytest.mark.live
def test_live_stations_and_metadata():
    client = USGSClient()
    stations = {s["station_id"]: s for s in client.get_all_stations()}
    assert len(stations) >= 20
    assert stations[TAYLOR]["has_hourly_swe"]
    assert stations[TAYLOR]["state"] == "CO"
    meta = client.get_metadata(TAYLOR)
    assert {"72341", "72189"} <= {v["name"] for v in meta["data_variables"]}


@pytest.mark.live
def test_live_hourly_and_daily():
    client = USGSClient()
    recs = client.get_data(
        TAYLOR,
        interval="hourly",
        begin_date="2025-01-01",
        end_date="2025-01-02",
        include_flags=True,
    )
    assert {r["variable"] for r in recs} == {"72341", "72189"}
    assert len([r for r in recs if r["variable"] == "72341"]) == 48
    assert all(r["units"] == "cm" for r in recs)
    assert all(r["datetime"].endswith(":00:00+00:00") for r in recs)
    daily = client.get_data(
        CAMBRIDGE, interval="daily", begin_date="2026-02-01", end_date="2026-02-07"
    )
    assert daily and {r["statistic"] for r in daily} == {"max"}
