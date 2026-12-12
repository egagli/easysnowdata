"""
USGS hourly snow stations (USGS Water Data APIs)
================================================

The U.S. Geological Survey runs a few dozen stations that measure snow water
equivalent (SWE) or snow depth, most of them Next Generation Water Observing
System (NGWOS) meteorological stations in the Colorado headwaters. They report
hourly or every 15 minutes through the USGS Water Data OGC API, and NRCS's
AWDB does not carry them. The data are public domain.

``USGSClient`` reads the API with no account; set ``API_USGS_PAT`` to an API
key for a higher rate limit. Station codes in ``esd.stations`` are the USGS
monitoring-location ids, ``USGS-<site number>``.

Most of these stations publish no daily values, so ask ``esd.stations.load``
for ``interval="hourly"`` and resample yourself. The figures show the stations,
then one winter of hourly SWE and snow depth at two Colorado stations.
"""

import easysnowdata as esd

print(esd.catalog.get("usgs-stations").sources)

# %%
# Every USGS station with a SWE or snow-depth series. Besides the mountain
# meteorological stations, the list holds highway and road-salt study sites in
# the Northeast that measure snow depth only.
stations = esd.stations.inventory(networks="usgs", source="clients")
print(stations[["name", "state", "elevation_m", "has_swe"]].to_string())

stations["measures"] = stations["has_swe"].map(
    {True: "SWE and depth", False: "depth only"}
)
ax = esd.plotting.points(
    stations,
    column="measures",
    legend_label="measures",
    title="USGS snow stations",
)

# %%
# Hourly SWE and snow depth at Taylor Pass and Ptarmigan, water year 2025. A
# value is the reading on the hour; the 15-minute readings in between are left
# out. Daily means come from an explicit resample, not from the API.
codes = ["USGS-390012106455401", "USGS-392954106162501"]
ds = esd.stations.load(
    stations.loc[codes],
    variables=["swe", "snwd"],
    interval="hourly",
    time="2024-10-01/2025-09-30",
)
daily = ds.resample(time="1D").mean()
print(daily)

ax = esd.plotting.timeseries(daily["swe"], title="Daily mean SWE, USGS")
