"""Reproduce the EV charging analysis. Run from the repository root with both input files present."""

# %% [markdown]
# # Residential charging under uncertain departures
#
# **Start here.** In Colab, choose **Runtime → Run all**. In Jupyter, choose **Run All Cells**. The first code cell prints **Setup complete**. Section 1 runs the scheduler checks. The upload prompt appears in Section 2 if the input files are missing.
#
# If the runtime disconnects or restarts, run all cells again from the top. Saved outputs from earlier sessions cannot initialise Python variables.
#
# This notebook processes two public data releases and compares six charging policies across 11 external sites. Use Python 3.13 with requirements.txt or Python 3.12 with requirements-py312.txt. A complete CPU run takes several minutes.
#
# In Colab select the original **jbks2rcwyj-1.zip** from [Mendeley Data v1](https://data.mendeley.com/datasets/jbks2rcwyj/1) when prompted. You may include **Dataset1_charging_reports.csv** from [Zenodo v2](https://zenodo.org/records/13896176) at the same prompt. The code otherwise attempts to retrieve it and verifies its checksum. Locally, place both input files in the working directory. No raw inputs or driver IDs are redistributed in the results.
#
# Leave MODE as "raw" to reproduce the paper. The optional "archives" setting rechecks the earlier Stage 5 and 6 ZIPs, optionally supplemented with 3, 4, 7 and 8. It cannot run the new policies or solve the optimisation. Use the two original datasets for those.
#
# Data attribution. Å. L. Sørensen, 2021, Mendeley Data v1, DOI 10.17632/jbks2rcwyj.1 and 2024, Zenodo v2, DOI 10.5281/zenodo.13896176. Both are CC BY 4.0. The outputs are derived analyses of these sources. All power limits are simulated.
#
# Table 3 reports the main comparisons, Table 4 covers sites, Table 5 covers delay horizons, Table 6 reports ablations and Table 7 gives hindsight bounds.
#
# ## 0. Run this setup cell first

# %%
# Run this cell first, including after a runtime restart.
_ev_completed = 0
import numpy as np

MODE = "raw"           # "raw" or "archives"
RUN_EXTRAS = True            # Raw mode only. Compare two more baselines and five delay horizons
RUN_BENCHMARK = True         # Raw mode only. Solve the expanded-cohort LP
DOWNLOAD_IN_COLAB = True

import sys, io, platform, json
from datetime import datetime, timezone
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from hashlib import md5, sha256
from zipfile import ZipFile, ZIP_DEFLATED
from urllib.request import urlopen
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import scipy
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

assert MODE in ("raw","archives")
OUT=Path("EV_revision_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f"))
FIG=OUT/"figures"
FIG.mkdir(parents=True)
plt.rcParams.update({"pdf.fonttype":42,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
versions=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,
              scipy=scipy.__version__,matplotlib=matplotlib.__version__,mode=MODE)
print(versions)
def find_input(name):
    return next((p for p in [Path(name),Path("upload")/name] if p.is_file()),None)
def require_upload(names):
    if all(find_input(n) for n in names): return
    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError("Place the following beside the notebook: "+", ".join(names)) from None
    print("Select the missing file(s)", [n for n in names if not find_input(n)])
    files.upload()
    if not all(find_input(n) for n in names):
        raise FileNotFoundError("Check the original filenames: "+", ".join(names))
def save(df, name):
    df.to_csv(OUT/(name+".csv"),index=False)
def hash_input(p):
    versions[p.name]=sha256(p.read_bytes()).hexdigest()
TRAIN_FRACTION = 0.70
MIN_TRAIN_SESSIONS = 50
MIN_TEST_ARRIVALS = 30
SHARED_LOCATION = "TRO_R"
VEHICLE_RATE_KW = 7.2
GARAGE_LIMITS_KW = (7.2, 14.4)
REVIEW_SECONDS = 300
DEFERRAL_HOURS = 1.0
GARAGE_PRIOR_SESSIONS = 10
ENERGY_WEIGHT = 0.0
TARGET_TOLERANCE_KWH = 0.001
NUMERICAL_TOLERANCE = 1e-8

FIFO = "First-come, first-served"
EARLIEST = "Earliest estimated departure"
SHORTEST = "Shortest remaining charge"
BENEFIT = "Expected benefit"
POLICY_ORDER = [FIFO, EARLIEST, SHORTEST, BENEFIT]

CAPACITY_SCENARIOS_KW=(7.2,14.4,21.6,28.8)
ENERGY_MULTIPLIERS=(0.8,1.,1.2)
LLF="Estimated least laxity"

_ev_completed = 1
print(f"Setup complete. NumPy {np.__version__} is ready. Continue with Section 1.")


# %% [markdown]
# ## 1. Check the scheduler independently of the data
# Use only completed sessions for the frozen empirical histories. A driver is represented by the recorded user ID within a site. Ties use remaining kWh, then arrival and session order. Review at five-minute intervals and each event. The one-hour delay is a scoring horizon. It does not lock a vehicle into a one-hour service block.

# %%
if globals().get("_ev_completed", 0) < 1:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 1
import numpy as np

class DurationHistory:
    def __init__(self, durations):
        self.durations = sorted(map(float, durations))
        self.tail_sums = np.r_[np.cumsum(self.durations[::-1])[::-1], 0.0].tolist()

    def benefits(self, elapsed_h, charge_h, horizon=1.):
        values = self.durations
        survivors = len(values) - bisect_right(values, elapsed_h)
        if not survivors:
            return 0, 0, 0.0

        finish = elapsed_h + charge_h
        deferred_start = elapsed_h + horizon
        deferred_finish = finish + horizon
        marginal_completions = bisect_left(values, deferred_finish) - bisect_left(values, finish)

        def excess(time_h):
            index = bisect_right(values, time_h)
            return self.tail_sums[index] - (len(values) - index) * time_h

        gained_hours = (
            excess(elapsed_h) - excess(finish) - excess(deferred_start) + excess(deferred_finish)
        )
        return survivors, marginal_completions, max(gained_hours, 0.0)


def build_case(garage, start, stop=None):
    group = garage.sort_values(["plugin_utc", "session_id"]).reset_index(drop=True)
    if stop is not None:
        group = group.loc[group["plugin_utc"].lt(stop)].reset_index(drop=True)
    training = group.loc[group["plugout_utc"].le(start)]
    if training.empty:
        raise ValueError("At least one completed session is required before rollout.")
    test = group["plugin_utc"].ge(start)
    if stop is not None:
        test &= group["plugout_utc"].le(stop)
    if not test.any():
        raise ValueError("The evaluation window has no fully observed arrivals.")

    default_duration = training["connection_h"].median()
    driver_medians = training.groupby("driver_id")["connection_h"].agg(["median", "count"])
    medians = driver_medians.loc[driver_medians["count"].ge(5), "median"]
    expected_h = group["driver_id"].map(medians).fillna(default_duration).to_numpy()
    garage_history = DurationHistory(training["connection_h"])
    by_arrival_time = {
        time_group: DurationHistory(records["connection_h"])
        for time_group, records in training.groupby("arrival_group")
        if len(records) >= 20
    }
    by_driver = {
        driver: DurationHistory(records["connection_h"])
        for driver, records in training.groupby("driver_id")
    }
    histories = [
        (by_driver.get(driver), by_arrival_time.get(time_group, garage_history))
        for driver, time_group in zip(group["driver_id"], group["arrival_group"])
    ]

    origin = group["plugin_utc"].min().floor("D")
    starts = (group["plugin_utc"] - origin).dt.total_seconds().to_numpy()
    leave = group["plugout_utc"].clip(upper=stop) if stop is not None else group["plugout_utc"]
    ends = (leave - origin).dt.total_seconds().to_numpy()
    switch = (start - origin).total_seconds()
    arrival_events, departure_events = defaultdict(list), defaultdict(list)
    for i, (arrival, departure) in enumerate(zip(starts, ends)):
        arrival_events[arrival].append(i)
        departure_events[departure].append(i)
    review_times = np.arange(switch, ends.max(), REVIEW_SECONDS)
    event_times = sorted(arrival_events.keys() | departure_events.keys() | set(review_times))

    return {
        "arrival_events": arrival_events, "departure_events": departure_events,
        "event_times": event_times, "starts": starts, "switch": switch,
        "targets": group["target_kwh"].to_numpy(dtype=float),
        "charge_window_h": (ends - starts) / 3600,
        "test": test.to_numpy(), "median_departure_s": starts + 3600 * expected_h,
        "history": histories,
    }


def benefit_priority(case, vehicle_power, energy_weight, horizon=1., prior_weight=10):
    if horizon<=0: raise ValueError("Delay must be positive")
    starts, prior = case["starts"], case["history"]

    def priority(i, remaining, now):
        elapsed_h = (now - starts[i]) / 3600
        charge_h = remaining[i] / vehicle_power
        driver, garage = prior[i]
        pseudo_count = prior_weight / len(garage.durations) if garage.durations else 0.
        survivors, completions, gained = garage.benefits(elapsed_h, charge_h, horizon)
        effective_n = pseudo_count * survivors
        completion_gain = pseudo_count * completions
        energy_gain = pseudo_count * gained
        if driver is not None:
            survivors, completions, gained = driver.benefits(elapsed_h, charge_h, horizon)
            effective_n += survivors
            completion_gain += completions
            energy_gain += gained
        score = 0.0
        if effective_n > 0:
            score = (completion_gain + energy_weight * energy_gain / horizon) / effective_n
        return -score, remaining[i], i

    return priority


def replay(case, cap_kw, priority=None, return_state=False):
    arrival_events, departure_events = case["arrival_events"], case["departure_events"]
    times, switch = case["event_times"], case["switch"]
    remaining = case["targets"].copy()
    vehicle_power = min(VEHICLE_RATE_KW, cap_kw)
    waiting = {}
    peak_kw = 0.0

    for boundary, next_boundary in zip(times, times[1:]):
        for session in departure_events.get(boundary, ()):
            waiting.pop(session, None)
        for session in arrival_events.get(boundary, ()):
            waiting[session] = None

        now = boundary
        while waiting and now < next_boundary:
            order = list(waiting)
            if priority is not None and now >= switch and len(order) * vehicle_power > cap_kw:
                order.sort(key=lambda i: priority(i, remaining, now))

            spare_kw = cap_kw
            allocation = {}
            for i in order:
                power_kw = min(vehicle_power, spare_kw)
                allocation[i] = power_kw
                spare_kw -= power_kw
                if spare_kw <= NUMERICAL_TOLERANCE:
                    break

            completion_s = min(remaining[i] * 3600 / kw for i, kw in allocation.items())
            stop = min(next_boundary, now + completion_s)
            elapsed = stop - now
            if elapsed <= 0:
                raise RuntimeError("Could not advance the simulation clock.")
            if now >= switch:
                peak_kw = max(peak_kw, sum(allocation.values()))
            for i, power_kw in allocation.items():
                remaining[i] = max(0.0, remaining[i] - power_kw * elapsed / 3600)
                if remaining[i] <= NUMERICAL_TOLERANCE:
                    remaining[i] = 0.0
                    waiting.pop(i)
            now = stop

    test = case["test"]
    misses = remaining >= TARGET_TOLERANCE_KWH
    rate_feasible = (
        case["targets"] - vehicle_power * case["charge_window_h"]
    ) < TARGET_TOLERANCE_KWH
    assert peak_kw <= cap_kw + NUMERICAL_TOLERANCE
    assert np.all((remaining >= 0) & (remaining <= case["targets"]))
    if return_state:
        return remaining, peak_kw
    return {
        "test_sessions": int(test.sum()), "missed_targets": int(np.sum(test & misses)),
        "missed_rate_feasible": int(np.sum(test & misses & rate_feasible)),
        "undelivered_kwh": remaining[test].sum(), "peak_kw": peak_kw,
    }

_ev_completed = 2


# %%
if globals().get("_ev_completed", 0) < 2:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 2
import numpy as np

from scipy.optimize import linprog
from scipy.sparse import coo_matrix

SOLVER_TOLERANCE_KWH = 1e-5


def energy_bounds(start_s, end_s, requests_kwh, garage_kw, vehicle_kw):
    active = requests_kwh > NUMERICAL_TOLERANCE
    starts = start_s[active]
    ends = end_s[active]
    energy = requests_kwh[active]
    if not len(energy):
        return 0.0, 0.0
    if np.any(ends <= starts):
        raise ValueError("The offline program needs positive connection windows.")

    vehicle_floor = np.maximum(energy - vehicle_kw * (ends - starts) / 3600, 0).sum()
    edges = np.unique(np.r_[starts, ends])
    hours = np.diff(edges) / 3600
    first = np.searchsorted(edges, starts)
    last = np.searchsorted(edges, ends)

    session_idx = np.repeat(np.arange(len(energy)), last - first)
    interval_idx = np.concatenate([np.arange(a, b) for a, b in zip(first, last)])
    variables = np.arange(len(session_idx))
    matrix = coo_matrix(
        (
            np.ones(2 * len(variables)),
            (np.r_[session_idx, len(energy) + interval_idx], np.tile(variables, 2)),
        ),
        shape=(len(energy) + len(hours), len(variables)),
    ).tocsr()
    limits = np.r_[energy, garage_kw * hours]
    max_energy = np.minimum(vehicle_kw * hours[interval_idx], energy[session_idx])
    solution = linprog(
        c=-np.ones(len(variables)),
        A_ub=matrix,
        b_ub=limits,
        bounds=np.column_stack((np.zeros(len(variables)), max_energy)),
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(f"Could not solve the hindsight allocation: {solution.message}")
    assert np.max(matrix @ solution.x - limits) <= SOLVER_TOLERANCE_KWH
    hindsight_floor = max(energy.sum() - solution.x.sum(), 0.0)
    assert hindsight_floor >= vehicle_floor - SOLVER_TOLERANCE_KWH
    return vehicle_floor, hindsight_floor


# Two simultaneous 4 kWh requests can receive only 6 kWh during one hour.
sample = np.array([0., 0.]), np.array([3600., 3600.]), np.array([4., 4.])
np.testing.assert_allclose(energy_bounds(*sample, 6.0, 7.2), [0., 2.])
# A vehicle capped at 7.2 kW cannot receive 10 kWh in one hour.
sample = np.array([0.]), np.array([3600.]), np.array([10.])
np.testing.assert_allclose(energy_bounds(*sample, 14.4, 7.2), [2.8, 2.8])
def audit_logic():
    # For each trial, compare the notebook's duration counts with direct enumeration.
    rng = np.random.default_rng(645)
    for _ in range(500):
        vals = rng.integers(1,250, size=70)/8
        h = DurationHistory(vals)
        e,s = rng.integers(1,290, size=2)/8
        alive, wins, gain = h.benefits(e,s)
        assert alive == (vals > e).sum()
        assert wins == ((vals >= e+s) & (vals < e+s+DEFERRAL_HOURS)).sum()
        true_gain = np.clip(vals-e,0,s) - np.clip(vals-e-DEFERRAL_HOURS,0,s)
        np.testing.assert_allclose(gain, true_gain.sum(), atol=1e-9)
    assert DurationHistory([1., 1.5, 2.5]).benefits(1.,.5)[:2] == (2,1)
    t0 = pd.Timestamp('2020-01-01',tz='UTC')
    def toy(later_hours):
        df=pd.DataFrame({'session_id':['a','b','c','d'], 'driver_id':['U','U','U','V'],
            'plugin_utc': t0+pd.to_timedelta([-4,-.5,0,0],unit='h'),
            'plugout_utc': t0+pd.to_timedelta([-3,1,1,later_hours],unit='h'),
            'target_kwh':[1.,7.2,3.6,7.2], 'arrival_group':[1,1,1,1]})
        df['connection_h']=(df.plugout_utc-df.plugin_utc).dt.total_seconds()/3600
        return build_case(df,t0)
    x=toy(1.)
    assert x['test'].tolist()==[False,False,True,True]
    assert x['history'][2][0].durations==[1.] and x['history'][2][1].durations==[1.]
    p=benefit_priority(x,7.2,0.)
    y=toy(3.)
    assert p(3,x['targets'],x['switch'])==benefit_priority(y,7.2,0.)(3,y['targets'],y['switch'])
    state,peak = replay(x,7.2,return_state=True)
    np.testing.assert_allclose(state,[0,0,0,7.2],atol=1e-7)
    np.testing.assert_allclose(peak,7.2)
    np.testing.assert_allclose(replay(x,14.4,return_state=True)[0],[0,0,0,3.6],atol=1e-7)
    print('Passed 500 score checks, interval endpoints, cutoff history, session selection, unchanged arrival score, carry-in and cap tests.')
audit_logic()

_ev_completed = 3


# %% [markdown]
# ## 2. Read the original sessions or precomputed site files
# The CSV is read as a semicolon-separated file with decimal commas. Ambiguous and non-existent local timestamps are excluded. The first scored day at each site is defined in UTC. The archive path below uses the exact filenames exported by stages 5 and 6.

# %%
if globals().get("_ev_completed", 0) < 3:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 3
import numpy as np

if MODE=='raw':
    require_upload(['jbks2rcwyj-1.zip'])

if MODE=="raw":
    name="Dataset1_charging_reports.csv"
    EXTERNAL_URL="https://zenodo.org/api/records/13896176/files/Dataset1_charging_reports.csv/content"
    checksum="8bb7463d760cc846271b1ed9bdf808fd"
    if find_input(name) is None:
        try:
            with urlopen(EXTERNAL_URL, timeout=45) as res:
                blob=res.read()
            if md5(blob,usedforsecurity=False).hexdigest()!=checksum:
                raise ValueError("Unexpected Zenodo file")
            Path(name).write_bytes(blob)
        except (OSError, ValueError) as err:
            print("Download failed.",err)
            require_upload([name])
    EXTERNAL_CSV=find_input(name)
    if md5(EXTERNAL_CSV.read_bytes(),usedforsecurity=False).hexdigest()!=checksum:
        raise ValueError("Use the original, unedited Dataset1 CSV from Zenodo v2.")
    hash_input(EXTERNAL_CSV)
    ORIGINAL_ZIP=find_input("jbks2rcwyj-1.zip")
    fields = {
        "location": "garage_id", "user_id": "driver_id", "session_id": "session_id",
        "plugin_time": "plugin_local", "plugout_time": "plugout_local", "energy_session": "target_kwh",
    }
    raw = pd.read_csv(
        EXTERNAL_CSV, sep=";", decimal=",", usecols=list(fields),
        dtype={"location": "string", "user_id": "string", "session_id": "string"},
    ).rename(columns=fields)
    for name in ("plugin_local", "plugout_local"):
        raw[name] = pd.to_datetime(raw[name], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    raw["target_kwh"] = pd.to_numeric(raw["target_kwh"], errors="coerce")

    if ORIGINAL_ZIP is not None:
        hash_input(ORIGINAL_ZIP)
        required = ["Start_plugin", "End_plugout", "El_kWh"]
        with ZipFile(ORIGINAL_ZIP) as source:
            members = [n for n in source.namelist() if Path(n).name == "Dataset 1_EV charging reports.csv"]
            if len(members) != 1:
                raise ValueError("The original ZIP must contain one charging-reports CSV.")
            with source.open(members[0]) as report:
                original = pd.read_csv(report, sep=";", decimal=",", usecols=required)
        original = original.rename(columns=dict(zip(required, ["plugin_local", "plugout_local", "target_kwh"])))
        for name in ("plugin_local", "plugout_local"):
            original[name] = pd.to_datetime(original[name], format="%d.%m.%Y %H:%M", errors="coerce")
        original["target_kwh"] = pd.to_numeric(original["target_kwh"], errors="coerce")


        def session_keys(table):
            return pd.DataFrame({
                "plug_in_minute": table["plugin_local"].dt.floor("min"),
                "unplug_minute": table["plugout_local"].dt.floor("min"),
                "energy_kwh_rounded": table["target_kwh"].round(2),
            }, index=table.index)


        old_keys = pd.MultiIndex.from_frame(session_keys(original).dropna().drop_duplicates())
        new_keys = session_keys(raw)
        raw["matched_original"] = new_keys.notna().all(axis=1) & pd.MultiIndex.from_frame(new_keys).isin(old_keys)
        assert raw.matched_original.sum()==6679
        assert raw.loc[raw.matched_original,"garage_id"].eq(SHARED_LOCATION).all()
        versions["cross_release_match"]="checked"
    else:
        print("Original ZIP absent. Excluding TRO_R. Matching count was not recomputed.")
        versions["cross_release_match"]="not performed"
        raw["matched_original"]=False
    raw["shared_location"] = raw["garage_id"].eq(SHARED_LOCATION)
    excluded = raw["shared_location"] | raw["matched_original"]

    for stem in ("plugin", "plugout"):
        raw[f"{stem}_utc"] = raw[f"{stem}_local"].dt.tz_localize(
            "Europe/Oslo", ambiguous="NaT", nonexistent="NaT"
        ).dt.tz_convert("UTC")
    raw["connection_h"] = (raw["plugout_utc"] - raw["plugin_utc"]).dt.total_seconds() / 3600
    valid = (
        raw["session_id"].notna() & raw["garage_id"].notna() & ~raw["session_id"].duplicated(keep=False)
        & raw["connection_h"].gt(0) & raw["target_kwh"].gt(0) & np.isfinite(raw["target_kwh"])
    )
    raw["usable_external"] = ~excluded & valid
    audit = raw.groupby("garage_id").agg(
        source_rows=("session_id", "size"), exact_overlap_matches=("matched_original", "sum"),
        shared_location=("shared_location", "max"), usable_external_sessions=("usable_external", "sum"),
    ).reset_index().rename(columns={"garage_id": "location"})
    if ORIGINAL_ZIP is None:
        audit["exact_overlap_matches"]=np.nan
    print(audit.to_string(index=False))

    external = raw.loc[raw["usable_external"]].copy()
    local = external["plugin_utc"].dt.tz_convert("Europe/Oslo")
    external["arrival_group"] = 4 * local.dt.dayofweek.ge(5).astype(int) + local.dt.hour // 6
    site_rows = []
    for location, site in external.groupby("garage_id"):
        arrivals = site["plugin_utc"].sort_values().reset_index(drop=True)
        cutoff = arrivals.iloc[int(TRAIN_FRACTION * len(arrivals))].floor("D")
        n_train = site["plugout_utc"].le(cutoff).sum()
        n_test = site["plugin_utc"].ge(cutoff).sum()
        n_carry_in = len(site) - n_train - n_test
        site_rows.append({
            "location": location, "cutoff_utc": cutoff, "completed_training": n_train,
            "carry_in": n_carry_in, "later_arrivals": n_test,
            "eligible": n_train >= MIN_TRAIN_SESSIONS and n_test >= MIN_TEST_ARRIVALS,
        })
    coverage = pd.DataFrame(site_rows)
    eligible = coverage.loc[coverage["eligible"]]
    if eligible.empty:
        raise ValueError("No external locations satisfy the chronology requirements.")
    print(f"External locations: {len(eligible)}. Later arrivals: {eligible['later_arrivals'].sum():,}.")
    save(audit,"source_audit")
    save(coverage,"coverage")
    assert len(raw)==35377 and len(external)==28657
    assert eligible.completed_training.sum()==19969 and eligible.carry_in.sum()==45
    assert len(eligible)==11 and eligible.later_arrivals.sum()==8643
    print(coverage.to_string(index=False))
else:
    a5="EV_Charging_Stage_5_Results.zip"
    a6="EV_Charging_Stage_6_Results.zip"
    require_upload([a5,a6])
    for n in [a5,a6]: hash_input(find_input(n))
    def table(archive,name):
        with ZipFile(find_input(archive)) as z:
            with z.open(name) as f:
                return pd.read_csv(f)
    site_metrics=table(a5,"site_policy_metrics.csv")
    coverage=table(a5,"site_coverage.csv")
    scenario_sites=table(a6,"site_sensitivity_metrics.csv")
    ablation_sites=table(a6,"site_ablation_metrics.csv")
    save(coverage,"coverage")
    versions["cross_release_match"]="archive mode, no raw matching"
    assert len(coverage)==11 and coverage.completed_training.sum()==19969 and coverage.carry_in.sum()==45
    print("Read results for",len(coverage),"sites.")

_ev_completed = 4


# %% [markdown]
# ## 3. Reproduce the 2021 tuning and garage comparisons
# Run the historical energy-weight search with the original 60-minute horizon and inspect the other horizons retrospectively. These sensitivity results do not select the primary rule. The tuning totals add the two limits over the same 700 arrivals.

# %%
if globals().get("_ev_completed", 0) < 4:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 4
import numpy as np

ORIGINAL_ZIP = find_input("jbks2rcwyj-1.zip") if MODE=="raw" else None
def development_experiments(ARCHIVE):
    """Replicate tuning and validation and add a retrospective delay check."""
    PILOT_GARAGE = "Bl2"
    TUNING_START = pd.Timestamp("2019-08-15", tz="UTC")
    TEST_START = pd.Timestamp("2019-11-13", tz="UTC")
    ENERGY_WEIGHTS=(0.,.25,1.,4.)
    source_columns = {
        "session_ID": "session_id",
        "Garage_ID": "garage_id",
        "User_ID": "driver_id",
        "Start_plugin": "plugin_utc",
        "End_plugout": "plugout_utc",
        "El_kWh": "target_kwh",
    }
    with ZipFile(ARCHIVE) as data:
        members = [
            name for name in data.namelist()
            if Path(name).name == "Dataset 1_EV charging reports.csv"
        ]
        if len(members) != 1:
            raise ValueError("The original session reports CSV must appear once in the ZIP.")
        with data.open(members[0]) as source:
            raw = pd.read_csv(
                source, sep=";", decimal=",", usecols=list(source_columns),
                dtype={"session_ID": "string", "Garage_ID": "string", "User_ID": "string"},
            ).rename(columns=source_columns)

    for column in ("plugin_utc", "plugout_utc"):
        raw[column] = (
            pd.to_datetime(raw[column], format="%d.%m.%Y %H:%M", errors="coerce")
            .dt.tz_localize("Europe/Oslo", ambiguous="NaT", nonexistent="NaT")
            .dt.tz_convert("UTC")
        )
    raw["target_kwh"] = pd.to_numeric(raw["target_kwh"], errors="coerce")
    raw["connection_h"] = (raw["plugout_utc"] - raw["plugin_utc"]).dt.total_seconds() / 3600
    valid = (
        raw["session_id"].notna() & raw["garage_id"].notna()
        & ~raw["session_id"].duplicated(keep=False)
        & raw["connection_h"].gt(0) & raw["target_kwh"].gt(0) & np.isfinite(raw["target_kwh"])
    )
    sessions = raw.loc[valid].sort_values(["garage_id", "plugin_utc", "session_id"]).copy()
    local_time = sessions["plugin_utc"].dt.tz_convert("Europe/Oslo")
    sessions["arrival_group"] = 4 * local_time.dt.dayofweek.ge(5).astype(int) + local_time.dt.hour // 6
    sessions["has_history"] = sessions["plugout_utc"].le(TEST_START)
    sessions["later_arrival"] = sessions["plugin_utc"].ge(TEST_START)
    coverage = sessions.groupby("garage_id").agg(
        training_sessions=("has_history", "sum"), later_arrivals=("later_arrival", "sum")
    ).reset_index()
    enough_test = coverage["later_arrivals"].ge(30)
    coverage["cohort"] = np.select(
        [
            coverage["garage_id"].eq(PILOT_GARAGE),
            enough_test & coverage["training_sessions"].ge(50),
            enough_test & coverage["training_sessions"].ge(10),
        ],
        ["Bl2 development", "Stage 3 garages", "Lower-history garages"],
        default="Outside evaluation",
    )
    print(coverage.groupby("cohort").agg(
        garages=("garage_id", "size"), later_arrivals=("later_arrivals", "sum")
    ).to_string())
    pilot = sessions.loc[sessions["garage_id"].eq(PILOT_GARAGE)]
    tuning = build_case(pilot, TUNING_START, stop=TEST_START)
    tune_rows = []
    for weight in ENERGY_WEIGHTS:
        for cap_kw in GARAGE_LIMITS_KW:
            score = benefit_priority(tuning, min(VEHICLE_RATE_KW, cap_kw), weight)
            tune_rows.append({
                "energy_weight": weight, "garage_cap_kw": cap_kw,
                **replay(tuning, cap_kw, score),
            })
    tuning_metrics = pd.DataFrame(tune_rows)
    tuning_totals = tuning_metrics.groupby("energy_weight", as_index=False)[
        ["missed_targets", "undelivered_kwh"]
    ].sum()
    completion_weight = tuning_totals.sort_values(
        ["missed_targets", "undelivered_kwh", "energy_weight"]
    )["energy_weight"].iloc[0]
    energy_weight = tuning_totals.sort_values(
        ["undelivered_kwh", "missed_targets", "energy_weight"]
    )["energy_weight"].iloc[0]
    print(f"Bl2 tuning arrivals: {tuning['test'].sum()}")
    print(tuning_totals.round(2).to_string(index=False))
    print(f"Selected weights: {completion_weight:g} for completion and {energy_weight:g} for energy")
    FIFO = "First-come, first-served"
    EARLIEST = "Earliest estimated departure"
    SHORTEST = "Shortest remaining charge"
    if completion_weight == energy_weight:
        candidate_weights = {"Expected benefit": completion_weight}
    else:
        candidate_weights = {
            "Expected benefit, completion weight": completion_weight,
            "Expected benefit, energy weight": energy_weight,
        }
    policy_order = [FIFO, EARLIEST, SHORTEST, *candidate_weights]
    validation_cohorts = ["Stage 3 garages", "Lower-history garages"]
    cohort_names = coverage.set_index("garage_id")["cohort"]
    scores = []
    for garage_id, group in sessions.groupby("garage_id"):
        cohort = cohort_names.loc[garage_id]
        if cohort not in validation_cohorts:
            continue
        case = build_case(group, TEST_START)
        estimated_departure = case["median_departure_s"]
        for cap_kw in GARAGE_LIMITS_KW:
            vehicle_power = min(VEHICLE_RATE_KW, cap_kw)
            priorities = {
                FIFO: None,
                EARLIEST: lambda i, remaining, now: (estimated_departure[i], i),
                SHORTEST: lambda i, remaining, now: (remaining[i], i),
                **{
                    name: benefit_priority(case, vehicle_power, weight)
                    for name, weight in candidate_weights.items()
                },
            }
            for policy, priority in priorities.items():
                scores.append({
                    "cohort": cohort, "garage_id": garage_id, "garage_cap_kw": cap_kw,
                    "policy": policy, **replay(case, cap_kw, priority),
                })

    garage_results = pd.DataFrame(scores)
    pooled = garage_results.groupby(["cohort", "garage_cap_kw", "policy"], sort=False).agg(
        garages=("garage_id", "nunique"),
        test_sessions=("test_sessions", "sum"),
        missed_targets=("missed_targets", "sum"),
        undelivered_kwh=("undelivered_kwh", "sum"),
        feasible_misses=("missed_rate_feasible", "sum"),
    ).reset_index().sort_values(["cohort", "garage_cap_kw"], kind="stable")
    print(pooled.round(2).to_string(index=False))

    assert len(raw)==6878 and len(sessions)==6827 and tuning["test"].sum()==700
    assert energy_weight==completion_weight==0
    assert len(coverage)==24
    save(coverage,'development_coverage')
    save(garage_results,'development_by_garage')
    save(pooled,'development_summary')
    save(tuning_metrics,'development_weight_tuning')
    results=[]
    for cap in GARAGE_LIMITS_KW:
        for minutes in (15,30,60,120):
            order=benefit_priority(tuning,VEHICLE_RATE_KW,0,horizon=minutes/60)
            results.append(dict(minutes=minutes,garage_cap_kw=cap,**replay(tuning,cap,order)))
    d=pd.DataFrame(results)
    print("Retrospective horizon check on Bl2")
    print(d.groupby('minutes')[['missed_targets','undelivered_kwh']].sum().round(3))
    save(d,'development_horizons')
    return pooled
if ORIGINAL_ZIP is not None:
    development_table=development_experiments(ORIGINAL_ZIP)

_ev_completed = 5


# %% [markdown]
# ## 4. External replay and ablation
# At each cap and multiplier, the same first-come, first-served prefix initializes all policies. Multipliers apply to the whole trace, including that prefix. This cell can take several minutes for the original data.

# %%
if globals().get("_ev_completed", 0) < 5:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 5

if MODE=="raw":
    groups = external.groupby("garage_id")
    cases = {
        site.location: build_case(groups.get_group(site.location), site.cutoff_utc)
        for site in eligible.itertuples(index=False)
    }
    for site in eligible.itertuples(index=False):
        assert cases[site.location]["test"].sum() == site.later_arrivals

    scenario_rows = []
    for location, case in cases.items():
        median_departure = case["median_departure_s"]
        for multiplier in ENERGY_MULTIPLIERS:
            scenario = {**case, "targets": case["targets"] * multiplier}
            for cap_kw in CAPACITY_SCENARIOS_KW:
                power_kw = min(VEHICLE_RATE_KW, cap_kw)
                priorities = {
                    FIFO: None,
                    EARLIEST: lambda i, remaining, now: (median_departure[i], i),
                    SHORTEST: lambda i, remaining, now: (remaining[i], i),
                    BENEFIT: benefit_priority(scenario, power_kw, ENERGY_WEIGHT),
                }
                for policy, priority in priorities.items():
                    scenario_rows.append({
                        "location": location, "garage_cap_kw": cap_kw,
                        "request_multiplier": multiplier, "policy": policy,
                        **replay(scenario, cap_kw, priority),
                    })

    scenario_sites = pd.DataFrame(scenario_rows)
    site_metrics=scenario_sites.loc[scenario_sites.request_multiplier.eq(1.) &
        scenario_sites.garage_cap_kw.isin(GARAGE_LIMITS_KW)].drop(columns="request_multiplier").copy()
    original_request=scenario_sites.request_multiplier.eq(1.)
    def unconditional_priority(case, vehicle_power):
        starts = case["starts"]
        histories = case["history"]

        def count_beneficial(history, finish, later_finish):
            values = history.durations
            return bisect_left(values, later_finish) - bisect_left(values, finish)

        def priority(i, remaining, now):
            driver, garage = histories[i]
            finish = (now - starts[i]) / 3600 + remaining[i] / vehicle_power
            later_finish = finish + DEFERRAL_HOURS
            count = GARAGE_PRIOR_SESSIONS * count_beneficial(garage, finish, later_finish) / len(garage.durations)
            total = GARAGE_PRIOR_SESSIONS
            if driver is not None:
                count += count_beneficial(driver, finish, later_finish)
                total += len(driver.durations)
            return -count / total, remaining[i], i

        return priority


    def arrival_ties(priority):
        def score(i, remaining, now):
            return priority(i, remaining, now)[0], i

        return score


    assert ENERGY_WEIGHT == 0, "The unconditional ablation uses the fixed completion score."
    original_caps = scenario_sites["garage_cap_kw"].isin(GARAGE_LIMITS_KW)
    full_policy = scenario_sites["policy"].eq(BENEFIT)
    ablation_cols = [
        "location", "garage_cap_kw", "policy", "test_sessions", "missed_targets",
        "missed_rate_feasible", "undelivered_kwh", "peak_kw",
    ]
    full = scenario_sites.loc[original_request & original_caps & full_policy, ablation_cols]
    ablation_rows = full.to_dict("records")
    for site in eligible.itertuples(index=False):
        location = site.location
        case = cases[location]
        group = groups.get_group(location)
        history = group.loc[group["plugout_utc"].le(site.cutoff_utc), "connection_h"]
        all_arrivals = DurationHistory(history)
        garage_only = {**case, "history": [(None, garage) for driver, garage in case["history"]]}
        ungrouped = {**case, "history": [(driver, all_arrivals) for driver, garage in case["history"]]}
        for cap_kw in GARAGE_LIMITS_KW:
            power_kw = min(VEHICLE_RATE_KW, cap_kw)
            choices = [
                ("Garage history only", garage_only, benefit_priority(garage_only, power_kw, ENERGY_WEIGHT)),
                ("All garage arrivals", ungrouped, benefit_priority(ungrouped, power_kw, ENERGY_WEIGHT)),
                ("Unconditional probabilities", case, unconditional_priority(case, power_kw)),
                ("Arrival-order ties", case, arrival_ties(benefit_priority(case, power_kw, ENERGY_WEIGHT))),
            ]
            for label, inputs, priority in choices:
                ablation_rows.append({
                    "location": location, "garage_cap_kw": cap_kw, "policy": label,
                    **replay(inputs, cap_kw, priority),
                })
    ablation_sites = pd.DataFrame(ablation_rows)
save(site_metrics,"site_policy_metrics")
save(scenario_sites,"site_sensitivity_metrics")
save(ablation_sites,"site_ablation_metrics")
def pool(df,keys):
    return df.groupby(keys,as_index=False)[["test_sessions","missed_targets","undelivered_kwh"]].sum()
summary=pool(site_metrics,["garage_cap_kw","policy"])
ablation=pool(ablation_sites,["garage_cap_kw","policy"])
print(summary.round(3).to_string(index=False))
print(ablation.round(3).to_string(index=False))
save(summary,"external_summary")
save(ablation,"ablation_summary")

_ev_completed = 6


# %% [markdown]
# ## 5. Reconcile the printed outcomes and calculate paired effects
# The constants in this cell are comparison values for the original policies and ablations in Tables 3 and 6. They are never passed to a scheduler or used in the figures. The primary bootstrap resamples whole sites 4,000 times, keeping policies paired within each cap. Changes are expected benefit minus the comparator. A negative change favours expected benefit. A positive percentage reduction favours expected benefit.

# %%
if globals().get("_ev_completed", 0) < 6:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 6
import numpy as np

def check_table(tab,targets):
    tab=tab.set_index(["garage_cap_kw","policy"])
    assert tab.index.is_unique and len(tab)==2*len(targets)
    for policy, vals in targets.items():
        for cap,(miss,kwh) in zip(GARAGE_LIMITS_KW,vals):
            row=tab.loc[(cap,policy)]
            assert row.test_sessions==8643 and row.missed_targets==miss, (cap,policy,row)
            assert abs(row.undelivered_kwh-kwh)<0.005001, (cap,policy,row)
check_table(summary,{
    FIFO:[(2470,22055.49),(707,3597.06)], EARLIEST:[(2253,20846.48),(514,2963.11)],
    SHORTEST:[(1233,22634.26),(325,2982.47)], BENEFIT:[(2085,20794.44),(419,2607.32)]})
check_table(ablation,{
    BENEFIT:[(2085,20794.44),(419,2607.32)], "Garage history only":[(1980,21891.26),(459,3216.24)],
    "All garage arrivals":[(2092,20765.),(416,2508.56)], "Unconditional probabilities":[(2041,21187.54),(409,2729.72)],
    "Arrival-order ties":[(2086,20792.70),(419,2606.96)]})
def validate_sites(df,idx):
    assert not df.duplicated(idx).any()
    assert set(df.location)==set(coverage.location)
    assert df.test_sessions.eq(df.location.map(coverage.set_index("location").later_arrivals)).all()
    assert np.isfinite(df[["test_sessions","missed_targets","undelivered_kwh"]]).all().all()
    assert (df.undelivered_kwh>=0).all() and df.missed_targets.between(0,df.test_sessions).all()
keys=["garage_cap_kw","location","policy"]
validate_sites(site_metrics,keys)
validate_sites(scenario_sites,keys+["request_multiplier"])
validate_sites(ablation_sites,keys)
assert len(site_metrics)==88 and len(scenario_sites)==528 and len(ablation_sites)==110
assert set(scenario_sites.policy)==set(POLICY_ORDER)
assert set(scenario_sites.garage_cap_kw)==set(CAPACITY_SCENARIOS_KW)
assert set(scenario_sites.request_multiplier)==set(ENERGY_MULTIPLIERS)
for tab in (scenario_sites.loc[scenario_sites.request_multiplier.eq(1)&scenario_sites.garage_cap_kw.isin(GARAGE_LIMITS_KW)],
            ablation_sites.loc[ablation_sites.policy.eq(BENEFIT)]):
    left=tab.set_index(keys).sort_index()
    right=site_metrics.set_index(keys).loc[left.index]
    for k in ("missed_targets","undelivered_kwh","test_sessions"):
        np.testing.assert_allclose(left[k],right[k],rtol=0,atol=1e-6)
print("The original policies and ablations in Tables 3 and 6 match at the displayed precision.")
rng = np.random.default_rng(42)
comparisons = []
for cap_kw, at_cap in site_metrics.groupby("garage_cap_kw"):
    method = at_cap.loc[at_cap["policy"].eq(BENEFIT)].set_index("location").sort_index()
    totals = method["test_sessions"].to_numpy()
    indices = rng.integers(len(method), size=(4000, len(method)))
    sampled_totals = totals[indices].sum(axis=1)
    for baseline_name in POLICY_ORDER[:-1]:
        baseline = at_cap.loc[at_cap["policy"].eq(baseline_name)].set_index("location").reindex(method.index)
        assert np.array_equal(totals, baseline["test_sessions"].to_numpy())
        missed = (method["missed_targets"] - baseline["missed_targets"]).to_numpy()
        energy = (method["undelivered_kwh"] - baseline["undelivered_kwh"]).to_numpy()
        missed_ci = np.quantile(100 * missed[indices].sum(axis=1) / sampled_totals, [0.025, 0.975])
        energy_ci = np.quantile(100 * energy[indices].sum(axis=1) / sampled_totals, [0.025, 0.975])
        comparisons.append({
            "garage_cap_kw": cap_kw, "baseline": baseline_name,
            "difference_missed_targets": missed.sum(),
            "miss_rate_change_pp": 100 * missed.sum() / totals.sum(),
            "miss_rate_ci_low_pp": missed_ci[0], "miss_rate_ci_high_pp": missed_ci[1],
            "difference_undelivered_kwh": energy.sum(),
            "energy_change_kwh_per_100": 100 * energy.sum() / totals.sum(),
            "energy_ci_low_kwh_per_100": energy_ci[0], "energy_ci_high_kwh_per_100": energy_ci[1],
            "locations_with_less_undelivered_energy": int(np.sum(energy < -1e-5)),
        })
paired = pd.DataFrame(comparisons)
print(paired.round(3).to_string(index=False))


save(paired,"paired_comparisons")
feas=site_metrics.groupby(["garage_cap_kw","policy"],as_index=False)[["test_sessions","missed_targets","missed_rate_feasible"]].sum()
feas["rate_infeasible"]=feas.missed_targets-feas.missed_rate_feasible
assert (feas.rate_infeasible==166).all()
feas["feasible_miss_pct"]=100*feas.missed_rate_feasible/(feas.test_sessions-feas.rate_infeasible)
save(feas,"feasibility")
print(feas.round(3).to_string(index=False))

_ev_completed = 7


# %% [markdown]
# ### Additional archive checks
# Stages 3, 4, 7 and 8 are optional. Each available archive is checked against the related tables. Stage 7 checks recompute totals from exported site bounds. Only raw mode can solve those programmes again.

# %%
if globals().get("_ev_completed", 0) < 7:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 7
import numpy as np

if MODE=="archives":
    stage_files={i:find_input(f"EV_Charging_Stage_{i}_Results.zip") for i in (3,4,5,6,7)}
    stage_files[8]=find_input("EV_Charging_Stage_8_Paper_Results.zip")
    def archived(i,n):
        with ZipFile(stage_files[i]) as z,z.open(n+".csv") as f:
            return pd.read_csv(f)
    def aligned(a,b,keys,measures):
        a=a.set_index(keys).sort_index()
        b=b.set_index(keys).sort_index()
        assert a.index.is_unique and a.index.equals(b.index)
        for k in measures:
            np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-7)
    for i,path in stage_files.items():
        if path is not None:
            hash_input(path)
    fields=["missed_targets","undelivered_kwh"]
    cols=["garage_cap_kw","policy"]
    aligned(paired,archived(5,"paired_comparisons"),["garage_cap_kw","baseline"],paired.columns[2:])
    assert (site_metrics.peak_kw<=site_metrics.garage_cap_kw+1e-8).all()
    print("The six paired comparisons, including all bootstrap endpoints, match the Stage 5 export.")
    if stage_files[4]:
        a4=archived(4,"garage_policy_metrics")
        c4=["cohort"]+cols
        v4=pool(a4,c4)
        aligned(v4,archived(4,"validation_summary"),c4,fields+["test_sessions"])
        save(v4,"development_rechecked")
        t=archived(4,"tuning_metrics")
        assert (t.test_sessions==700).all()
        print("Stage 4 development totals agree. Tuning totals over both caps follow.")
        print(t.groupby("energy_weight")[fields].sum().round(3))
        if stage_files[3]:
            a3=archived(3,"garage_policy_metrics")
            shared=["garage_id"]+cols
            aligned(a3.merge(a4[shared],on=shared),a4[a4.cohort.eq("Stage 3 garages")&a4.policy.isin(a3.policy)],
                    shared,fields+["test_sessions","peak_kw"])
            print("The shared Stage 3 and 4 baseline results agree.")
    if stage_files[7]:
        a7=archived(7,"online_site_metrics")
        k=["location"]+cols
        later=a7[k+["later_arrivals_"+x for x in fields]].rename(columns={"later_arrivals_"+x:x for x in fields})
        aligned(site_metrics,later,k,fields)
        b7=archived(7,"hindsight_site_bounds")
        joined=a7.merge(b7,on=["location","garage_cap_kw"],validate="m:1")
        assert len(joined)==len(a7) and (joined.undelivered_kwh>=joined.hindsight_floor_kwh-1e-6).all()
        assert (joined.pending_carry_in_x==joined.pending_carry_in_y).all()
        chk=joined.groupby(cols,as_index=False)[["undelivered_kwh","hindsight_floor_kwh","pending_carry_in_x"]].sum()
        chk=chk.rename(columns={"pending_carry_in_x":"pending_carry_in"})
        chk["gap_to_hindsight_kwh"]=chk.undelivered_kwh-chk.hindsight_floor_kwh
        aligned(chk,archived(7,"benchmark_summary"),cols,["undelivered_kwh","hindsight_floor_kwh","pending_carry_in","gap_to_hindsight_kwh"])
        save(chk,"rechecked_hindsight")
        gaps=chk.pivot(index="garage_cap_kw",columns="policy",values="gap_to_hindsight_kwh")
        pct=100*(gaps[EARLIEST]-gaps[BENEFIT])/gaps[EARLIEST]
        np.testing.assert_allclose(pct,archived(7,"gap_summary").sort_values("garage_cap_kw")["percent_of_earliest_departure_gap_closed"],atol=1e-7,rtol=0)
        print("Stage 7 later-arrival totals agree and recomputed gap closures (%) are",pct.round(3).to_list())
    if stage_files[8]:
        checked=[]
        for record in archived(8,"tables/source_manifest").itertuples():
            path=stage_files[record.stage]
            if path:
                assert record.sha256==versions[path.name],f"Mismatch with source manifest for Stage {record.stage}"
                checked.append(record.stage)
        aligned(paired,archived(8,"tables/external_paired_effects"),["garage_cap_kw","baseline"],paired.columns[2:])
        aligned(summary,archived(8,"tables/external_validation"),cols,fields+["test_sessions"])
        aligned(ablation,archived(8,"tables/ablation"),cols,fields+["test_sessions"])
        fields6=["request_multiplier"]+cols
        aligned(pool(scenario_sites,fields6),archived(8,"tables/sensitivity_outcomes"),fields6,fields+["test_sessions"])
        print("Stage 8 results agree. Source archive checksums confirmed for stages",checked)

_ev_completed = 8


# %% [markdown]
# ## 6. Site influence and all 12 sensitivity scenarios
# Recalculate percentage reductions with the comparator total after each exclusion. The site table also reports the equally weighted mean of site effects separately from the pooled result. A tie is an absolute difference of at most 0.00001 kWh. The checks file flags text requiring an update if any draft claim differs.

# %%
if globals().get("_ev_completed", 0) < 8:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 8
import numpy as np

def compare_sites(df):
    x=df.loc[df.policy.eq(BENEFIT)].set_index("location").sort_index()
    b=df.loc[df.policy.eq(EARLIEST)].set_index("location").sort_index()
    assert x.index.equals(b.index) and x.test_sessions.equals(b.test_sessions) and len(x)==11
    return pd.DataFrame(dict(n=x.test_sessions,base_kwh=b.undelivered_kwh,
        delta_kwh=x.undelivered_kwh-b.undelivered_kwh,
        delta_misses=x.missed_targets-b.missed_targets)).reset_index()
site_rows=[]; scenario_rows=[]; influence=[]
for (mult,cap),tab in scenario_sites.groupby(["request_multiplier","garage_cap_kw"]):
    x=compare_sites(tab)
    n=x.n.sum()
    assert n==8643
    delta=x.delta_kwh.sum()
    m=x.delta_misses.sum()
    scenario_rows.append(dict(multiplier=mult,cap=cap,delta_misses=m,delta_kwh=delta,
                              pooled_kwh_per100=100*delta/n,
                              mean_site_kwh_per100=(100*x.delta_kwh/x.n).mean()))
    if mult==1. and cap in GARAGE_LIMITS_KW:
        site_rows.append(x.assign(cap=cap))
        for row in x.itertuples():
            other=x.loc[x.location.ne(row.location)]
            influence.append(dict(cap=cap,excluded=row.location,n=other.n.sum(),
                delta_misses=other.delta_misses.sum(),delta_kwh=other.delta_kwh.sum(),
                reduction_pct=-100*other.delta_kwh.sum()/other.base_kwh.sum() if other.base_kwh.sum()>0 else np.nan))
site_effects=pd.concat(site_rows,ignore_index=True)
sensitivity=pd.DataFrame(scenario_rows)
loo=pd.DataFrame(influence)
save(site_effects,"site_differences")
save(sensitivity,"sensitivity")
save(loo,"leave_one_site_out")
print(loo.round(3).to_string(index=False))
print(sensitivity.round(3).to_string(index=False))
r=loo.loc[loo.cap.eq(14.4)]
x=r.loc[r.excluded.eq("OSL_S")].iloc[0]
d=site_effects.loc[site_effects.cap.eq(14.4)].set_index("location").delta_kwh
dt=site_effects.loc[site_effects.cap.eq(7.2)].set_index("location").delta_kwh
stress=sensitivity.query("cap==7.2 and multiplier==1.2").iloc[0]
claims=[
    ("14.4 kW lower, tied, higher by site", ((d< -1e-5).sum(),(d.abs()<=1e-5).sum(),(d>1e-5).sum()), (5,4,2)),
    ("14.4 kW OSL_S change",round(d["OSL_S"],2),-273.69),
    ("14.4 kW OSL_S share (%)",round(100*d["OSL_S"]/d.sum(),1),76.9),
    ("14.4 kW leave-one-out range (%)",(round(r.reduction_pct.min(),2),round(r.reduction_pct.max(),2)),(3.75,22.64)),
    ("14.4 kW without OSL_S",(x.n,x.delta_misses,round(x.delta_kwh,2),round(x.reduction_pct,2)),(5705,-59,-82.10,3.75)),
    ("7.2 kW without OSL_S (%)",round(loo.query("cap==7.2 and excluded=='OSL_S'").iloc[0].reduction_pct,2),-0.57),
    ("7.2 kW TRO and OSL_S changes",(round(dt["TRO"],2),round(dt["OSL_S"],2)),(110.31,-113.32)),
    ("Scenarios with fewer misses and scenarios with less shortfall",((sensitivity.delta_misses<0).sum(),(sensitivity.delta_kwh<0).sum()),(12,9)),
    ("120% at 7.2 kW",(stress.delta_misses,round(stress.delta_kwh,2)),(-203,21.83))]
check=pd.DataFrame([dict(claim=label,observed=str(tuple(v.item() if isinstance(v,np.generic) else v for v in o) if isinstance(o,tuple) else o),draft=str(t),matches=o==t) for label,o,t in claims])
print(check.to_string(index=False))
save(check,"manuscript_claim_checks")
if not check.matches.all():
    print("WARNING • Resolve the flagged manuscript claims before using the plots.")

_ev_completed = 9


# %% [markdown]
# ## 7. Rebuild the plots for the original comparisons
# Archive mode shows the original three baselines. In raw mode section 11 updates the paired figure with Dynamic EED and estimated least laxity.

# %%
if globals().get("_ev_completed", 0) < 9:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 9
import numpy as np

def save_chart(fig,name):
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight",pad_inches=.05)
    plt.show()
    plt.close(fig)

def make_paired(tab):
    labels={FIFO:"First-come, first-served",EARLIEST:"Earliest estimated departure",SHORTEST:"Shortest remaining charge"}
    if 'Dynamic EED' in set(tab.baseline):
        labels={FIFO:'First-come, first-served',EARLIEST:'Static EED','Dynamic EED':'Dynamic EED',
                SHORTEST:'Shortest remaining charge',LLF:'Estimated least laxity'}
    k=len(labels)
    cols={7.2:"#04665E",14.4:"#904119"}
    fig,axes=plt.subplots(1,2,figsize=(8.7,1.05+.68*k),sharey=True,layout="constrained",gridspec_kw={"wspace":0.1})
    chart=[("miss_rate_change_pp","miss_rate_ci_low_pp","miss_rate_ci_high_pp","Miss rate","Percentage points"),
           ("energy_change_kwh_per_100","energy_ci_low_kwh_per_100","energy_ci_high_kwh_per_100","Energy shortfall","kWh per 100 arrivals")]
    pos=np.r_[np.arange(2*k,k,-1),np.arange(k,0,-1)-.5]
    data=tab.set_index(["garage_cap_kw","baseline"]).loc[[(c,b) for c in GARAGE_LIMITS_KW for b in labels]].reset_index()
    for ax,(m,low,high,title,unit) in zip(axes,chart):
        ax.set_ylim(-0.12,2*k+.62)
        ax.set_title(title,fontsize=11,weight="bold",loc="left",pad=9)
        ax.set_xlabel(unit)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e0e6e8",lw=.65)
        ax.axvline(0,color="#424c59",ls="--",lw=.85)
        ax.axhline(k+.25,color="#cad3d5",lw=.7)
        for y,(_,r) in zip(pos,data.iterrows()):
            v=r[m]
            ax.errorbar(v,y,xerr=[[v-r[low]],[r[high]-v]],color=cols[r.garage_cap_kw],
                        fmt="o" if r.garage_cap_kw==7.2 else "s",markersize=4.7,capsize=3,lw=1.5)
        ax.tick_params(axis="y",length=0,pad=7,labelsize=9.1)
        ax.tick_params(axis="x",labelsize=9.1)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#b2bfc3")
        ax.margins(x=.08)
    axes[0].set_yticks(pos,[f"{labels[r.baseline]}   {r.garage_cap_kw:g} kW" for r in data.itertuples()])
    return fig

save_chart(make_paired(paired),"EV_Paired_Effects")
swide=site_effects.pivot(index="location",columns="cap",values="delta_kwh").sort_values(14.4)
fig,axes=plt.subplots(1,2,figsize=(8.2,4.4),sharey=True,layout="constrained")
for ax,cap in zip(axes,GARAGE_LIMITS_KW):
    v=swide[cap].to_numpy()
    span=max(abs(v).max(),1)
    ax.axvline(0,color="#404b50",lw=.8)
    ax.barh(np.arange(len(v)),v,height=.56,color=["#04665E" if w<0 else "#934623" for w in v])
    ax.set_yticks(np.arange(len(v)),swide.index)
    for j,w in enumerate(v):
        ax.text(w+(.018*span if w>=0 else -.018*span),j,f"{w:+.2f}" if abs(w)>=.005 else ("0" if abs(w)<=1e-5 else ("<0.005" if w>0 else ">−0.005")),
                va="center",ha="right" if w<0 else "left",fontsize=8.7)
    ax.set_xlim(min(v.min(),0)-.45*span,max(v.max(),0)+.35*span)
    ax.set_title(f"{cap:g} kW site limit",weight="bold",loc="left")
    ax.set_xlabel("Difference in shortfall (kWh)")
    ax.grid(axis="x",alpha=.2)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
axes[0].invert_yaxis()
save_chart(fig,"EV_Site_Differences")
fig,axes=plt.subplots(1,2,figsize=(8.35,2.65),layout="constrained")
for ax,key,title in zip(axes,["delta_misses","delta_kwh"],["Missed targets (count)","Energy shortfall (kWh)"]):
    v=sensitivity.pivot(index="multiplier",columns="cap",values=key).loc[list(ENERGY_MULTIPLIERS),list(CAPACITY_SCENARIOS_KW)].to_numpy()
    extent=max(np.abs(v).max(),.01)
    ax.imshow(v,cmap="BrBG_r",vmin=-extent,vmax=extent,aspect="auto",interpolation="nearest")
    for (j,k),w in np.ndenumerate(v):
        label=f"{w:+.0f}" if key=="delta_misses" else f"{w:+,.2f}"
        ax.text(k,j,label,ha="center",va="center",fontsize=9.2,color="white" if abs(w)>.51*extent else "#14232a")
    ax.set_yticks(range(3),["80%","100%","120%"])
    ax.set_xticks(range(4),["7.2","14.4","21.6","28.8"])
    ax.set_xlabel("Site limit (kW)")
    ax.set_ylabel("Energy target")
    ax.set_title(title,weight="bold",loc="left",fontsize=10.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
save_chart(fig,"EV_Sensitivity")
captions=[
    ("EV_Paired_Effects","Expected benefit minus each baseline at 11 sites. Points show pooled effects. Bars show 95\\% paired site bootstrap intervals from 4,000 draws. Negative values favour expected benefit."),
    ("EV_Site_Differences","Energy shortfall under expected benefit minus that under earliest estimated departure, by site. Negative values favour expected benefit. The two panels have different horizontal scales."),
    ("EV_Sensitivity","Differences in missed targets and energy shortfall relative to earliest estimated departure. Target levels are percentages of recorded energy. Negative values favour expected benefit. Each panel uses its own colour scale.")]
lines=[]
for name,caption in captions:
    lines.extend([r"\begin{figure}[tbp]",r"\centering",r"\includegraphics[width=\linewidth]{figures/"+name+".pdf}",
                  r"\caption{"+caption+"}",r"\label{fig:"+name+"}",r"\end{figure}",""])
(OUT/"figure_includes.tex").write_text("\n".join(lines),encoding="utf-8")

_ev_completed = 10


# %% [markdown]
# ## 8. Verify the hindsight calculation
# Replay the common first-come, first-served prefix. Include only unfinished carry-in energy in addition to the scored arrivals. The LP knows connection windows and minimizes energy shortfall. Its objective differs from minimizing the number of misses.

# %%
if globals().get("_ev_completed", 0) < 10:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 10
import numpy as np

if MODE=="raw" and RUN_BENCHMARK:
    FIFO = "First-come, first-served"
    EARLIEST = "Earliest estimated departure"
    SHORTEST = "Shortest remaining charge"
    BENEFIT = "Expected benefit"
    POLICY_ORDER = [FIFO, EARLIEST, SHORTEST, BENEFIT]

    groups = external.groupby("garage_id")
    online_rows, reference_rows = [], []
    for site in eligible.itertuples(index=False):
        case = build_case(groups.get_group(site.location), site.cutoff_utc)
        later = case["test"]
        assert later.sum() == site.later_arrivals
        starts = case["starts"]
        cutoff_s = case["switch"]
        end_s = np.empty_like(starts)
        for time_s, sessions_at_time in case["departure_events"].items():
            end_s[sessions_at_time] = time_s
        connected_at_cutoff = (starts < cutoff_s) & (end_s > cutoff_s)
        before = {**case, "event_times": [t for t in case["event_times"] if t <= cutoff_s]}
        assert before["event_times"][-1] == cutoff_s
        median_departure = case["median_departure_s"]

        for cap_kw in GARAGE_LIMITS_KW:
            vehicle_kw = min(VEHICLE_RATE_KW, cap_kw)
            initial_remaining, _ = replay(before, cap_kw, return_state=True)
            np.testing.assert_allclose(initial_remaining[later], case["targets"][later], rtol=0, atol=1e-8)
            carry_in = connected_at_cutoff & (initial_remaining > NUMERICAL_TOLERANCE)
            scored = later | carry_in
            initial_requests = initial_remaining[scored]
            vehicle_floor, hindsight_floor = energy_bounds(
                np.maximum(starts[scored], cutoff_s), end_s[scored],
                initial_requests, cap_kw, vehicle_kw,
            )
            reference_rows.append({
                "location": site.location, "garage_cap_kw": cap_kw,
                "cutoff_utc": site.cutoff_utc,
                "later_arrivals": int(later.sum()), "pending_carry_in": int(carry_in.sum()),
                "carry_in_request_kwh": initial_remaining[carry_in].sum(),
                "total_requests_kwh": initial_requests.sum(),
                "vehicle_rate_floor_kwh": vehicle_floor,
                "hindsight_floor_kwh": hindsight_floor,
            })

            priorities = {
                FIFO: None,
                EARLIEST: lambda i, remaining, now: (median_departure[i], i),
                SHORTEST: lambda i, remaining, now: (remaining[i], i),
                BENEFIT: benefit_priority(case, vehicle_kw, ENERGY_WEIGHT),
            }
            for policy, priority in priorities.items():
                remaining, peak = replay(case, cap_kw, priority, return_state=True)
                undelivered = remaining[scored].sum()
                assert undelivered >= hindsight_floor - SOLVER_TOLERANCE_KWH
                online_rows.append({
                    "location": site.location, "garage_cap_kw": cap_kw, "policy": policy,
                    "later_arrivals": int(later.sum()), "pending_carry_in": int(carry_in.sum()),
                    "undelivered_kwh": undelivered,
                    "missed_targets": int((remaining[scored] >= TARGET_TOLERANCE_KWH).sum()),
                    "later_arrivals_undelivered_kwh": remaining[later].sum(),
                    "later_arrivals_missed_targets": int((remaining[later] >= TARGET_TOLERANCE_KWH).sum()),
                    "peak_kw": peak,
                })

    references = pd.DataFrame(reference_rows)
    online = pd.DataFrame(online_rows)
    pooled = online.groupby(["garage_cap_kw", "policy"], sort=False).agg(
        locations=("location", "nunique"),
        later_arrivals=("later_arrivals", "sum"),
        pending_carry_in=("pending_carry_in", "sum"),
        missed_targets=("missed_targets", "sum"),
        undelivered_kwh=("undelivered_kwh", "sum"),
        later_arrivals_missed_targets=("later_arrivals_missed_targets", "sum"),
        later_arrivals_undelivered_kwh=("later_arrivals_undelivered_kwh", "sum"),
    ).reset_index()
    floors = references.groupby("garage_cap_kw", as_index=False)[
        ["total_requests_kwh", "vehicle_rate_floor_kwh", "hindsight_floor_kwh"]
    ].sum()
    pooled = pooled.merge(floors, on="garage_cap_kw", validate="many_to_one")
    pooled["gap_to_hindsight_kwh"] = pooled["undelivered_kwh"] - pooled["hindsight_floor_kwh"]
    print(pooled.round(2).to_string(index=False))
    gaps = pooled.pivot(index="garage_cap_kw", columns="policy", values="gap_to_hindsight_kwh")
    gap_summary = pd.DataFrame({
        "garage_cap_kw": gaps.index,
        "earliest_departure_gap_kwh": gaps[EARLIEST].to_numpy(),
        "expected_benefit_gap_kwh": gaps[BENEFIT].to_numpy(),
        "gap_closed_kwh": (gaps[EARLIEST] - gaps[BENEFIT]).to_numpy(),
    })
    positive = gap_summary["earliest_departure_gap_kwh"].gt(SOLVER_TOLERANCE_KWH)
    gap_summary["percent_of_earliest_departure_gap_closed"] = (
        100 * gap_summary["gap_closed_kwh"]
        / gap_summary["earliest_departure_gap_kwh"].where(positive)
    )
    print(gap_summary.round(2).to_string(index=False))

    save(references,"hindsight_site_bounds")
    save(online,"hindsight_policy_results")
    save(pooled,"benchmark_summary")
    save(gap_summary,"gap_summary")
    for cap,ncarry,floor,gap_closed in [(7.2,22,16435.33,1.29),(14.4,17,940.69,17.59)]:
        block=pooled[pooled.garage_cap_kw.eq(cap)]
        assert (block.pending_carry_in==ncarry).all()
        assert np.allclose(block.hindsight_floor_kwh,floor,atol=.005001,rtol=0)
        value=gap_summary.loc[gap_summary.garage_cap_kw.eq(cap),"percent_of_earliest_departure_gap_closed"].iat[0]
        assert abs(value-gap_closed)<.005001
        for rec in block.itertuples():
            match=summary.loc[summary.garage_cap_kw.eq(cap)&summary.policy.eq(rec.policy)].iloc[0]
            assert rec.later_arrivals_missed_targets==match.missed_targets
            assert abs(rec.later_arrivals_undelivered_kwh-match.undelivered_kwh)<1e-5
    print("Table 7 matched. Later-arrival outcomes also agree with Table 3.")
else:
    print("No LP rerun in this mode.")

_ev_completed = 11


# %% [markdown]
# ## 9. Dynamic earliest estimated departure (EED), least laxity and horizons
# Estimated least laxity uses the same frozen median departure as the deadline baseline. It orders by estimated departure minus current time minus remaining hours of charging. Subtracting the same current time from every score would leave the ordering unchanged. Extra deferral horizons retain the five-minute review clock. Do not use this external cohort to choose a replacement policy and then claim independent validation.
#
#
# Dynamic EED uses the same frozen histories and the same relative weights as expected benefit. At each decision, it takes the lower weighted median of total durations strictly longer than elapsed time and adds it to arrival time. If the tail is empty it reverts to the original static deadline. Ties follow arrival order. This tests whether simply updating a deadline can explain the gain.
#
# The table at the end of this section uses **alternative minus full scheduler** so negative values favour the alternative. Both modes include the version without arrival grouping. Raw mode also runs the new policies and horizons when RUN_EXTRAS is enabled. The 60-minute result is a consistency check. Intervals are descriptive and unadjusted for multiple comparisons.

# %%
if globals().get("_ev_completed", 0) < 11:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 11
import numpy as np

def conditional_table(driver,garage):
    # Multiply all weights by the site sample size to keep ranks exact.
    weight=defaultdict(int)
    assert int(GARAGE_PRIOR_SESSIONS)==GARAGE_PRIOR_SESSIONS
    for d in garage.durations:
        weight[d]+=int(GARAGE_PRIOR_SESSIONS)
    if driver is not None:
        for d in driver.durations:
            weight[d]+=len(garage.durations)
    times=sorted(weight)
    cumulative=np.cumsum([weight[t] for t in times],dtype=np.int64).tolist()
    return times,cumulative

def conditional_duration(table,elapsed):
    times,cumulative=table
    k=bisect_right(times,elapsed)
    if k==len(times):return None
    skipped=cumulative[k-1] if k else 0
    rank=skipped+(cumulative[-1]-skipped+1)//2
    return times[bisect_left(cumulative,rank)]

def updated_priority(case):
    cache={}
    def priority(i,remaining,now):
        pair=case['history'][i]
        if pair not in cache: cache[pair]=conditional_table(*pair)
        start=case['starts'][i]
        duration=conditional_duration(cache[pair],(now-start)/3600)
        deadline=case['median_departure_s'][i] if duration is None else start+3600*duration
        return deadline,i
    return priority

def check_conditional_median():
    rng=np.random.default_rng(657)
    for _ in range(100):
        a=rng.integers(1,10,size=rng.integers(1,21)).tolist()
        b=rng.integers(1,10,size=rng.integers(0,12)).tolist()
        tab=conditional_table(DurationHistory(b) if b else None,DurationHistory(a))
        sample=sorted(a*int(GARAGE_PRIOR_SESSIONS)+b*len(a))
        for elapsed in range(10):
            tail=[d for d in sample if d>elapsed]
            assert conditional_duration(tab,elapsed)==(tail[(len(tail)-1)//2] if tail else None)
    toy=dict(history=[(None,DurationHistory([1,2]))],starts=[100],median_departure_s=[5500])
    func=updated_priority(toy)
    assert func(0,None,100)==(3700,0) and func(0,None,3700)==(7300,0)
    assert func(0,None,7300)==(5500,0)
check_conditional_median()

def extra_runs(cases):
    records=[]
    for loc,case in cases.items():
        for cap in GARAGE_LIMITS_KW:
            p=min(VEHICLE_RATE_KW,cap)
            def priority(i,remaining,now):
                return case["median_departure_s"][i]-3600*remaining[i]/p,i
            records.append(dict(location=loc,garage_cap_kw=cap,policy=LLF,
                **replay(case,cap,priority)))
            records.append(dict(location=loc,garage_cap_kw=cap,policy="Dynamic EED",
                **replay(case,cap,updated_priority(case))))
            for minutes in (5,15,30,60,120):
                trial=benefit_priority(case,p,0.,horizon=minutes/60)
                records.append(dict(location=loc,garage_cap_kw=cap,
                    policy=f"Benefit {minutes} min",**replay(case,cap,trial)))
    return pd.DataFrame(records)
if MODE=="raw" and RUN_EXTRAS:
    extra=extra_runs(cases)
    xp=pool(extra,["garage_cap_kw","policy"])
    for metric in ["missed_targets","undelivered_kwh"]:
        np.testing.assert_allclose(xp.loc[xp.policy.eq("Benefit 60 min"),metric],
                                   summary.loc[summary.policy.eq(BENEFIT),metric],atol=1e-5,rtol=0)
    print(xp.round(3).to_string(index=False))
    save(extra,"exploratory_site_metrics")
    save(xp,"exploratory_summary")
else:
    print("No additional simulations in this mode.")

def exploratory_differences(variants,full):
    rows=[]
    random=np.random.default_rng(42)
    for cap,frame in full[full.policy.eq(BENEFIT)].groupby('garage_cap_kw'):
        base=frame.set_index('location').sort_index()
        n=base.test_sessions.to_numpy()
        draws=random.integers(len(n),size=(4000,len(n)))
        total=n[draws].sum(axis=1)
        for name,df in variants.loc[variants.garage_cap_kw.eq(cap)].groupby('policy'):
            other=df.set_index('location').reindex(base.index)
            assert np.array_equal(n,other.test_sessions.to_numpy())
            result=dict(cap_kw=cap,alternative=name)
            for col,label in [('missed_targets','miss_pp'),('undelivered_kwh','kwh_per_100')]:
                delta=(other[col]-base[col]).to_numpy()
                result[label]=100*delta.sum()/n.sum()
                result[label+'_low'],result[label+'_high']=np.quantile(
                    100*delta[draws].sum(axis=1)/total,[.025,.975])
            rows.append(result)
    return pd.DataFrame(rows)
alts=ablation_sites[ablation_sites.policy.eq('All garage arrivals')].copy()
if MODE=='raw' and RUN_EXTRAS:alts=pd.concat([alts,extra],ignore_index=True)
explore=exploratory_differences(alts,site_metrics)
save(explore,'exploratory_differences')
print('Exploratory differences, alternative minus expected benefit')
print(explore.round(3).to_string(index=False))

_ev_completed = 12


# %% [markdown]
# ## 10. Exclude the current user from the reference distribution
# Keep the user's personal history intact. Filter the reference block first, then apply the minimum count using only other users. Use a site-wide pool of other users if needed. With an empty pool the score uses personal history only. Four separate variants vary either the reference weight or the threshold. All use the original delay.

# %%
if globals().get("_ev_completed", 0) < 12:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 12

def other_users(garage,start,case,exclude=True,threshold=20):
    """Keep personal history. Optionally remove the same driver from every site pool before testing support."""
    g=garage.sort_values(['plugin_utc','session_id']).reset_index(drop=True)
    train=g[g.plugout_utc.le(start)]
    assert not g.driver_id.isna().any() and len(g)==len(case['history'])
    blocks={k:v for k,v in train.groupby('arrival_group')}
    cache={}
    histories=[]
    for (driver,key),(personal,_) in zip(zip(g.driver_id,g.arrival_group),case['history']):
        stamp=(driver if exclude else None,key)
        if stamp not in cache:
            block=blocks.get(key,train.iloc[:0])
            if exclude: block=block[block.driver_id.ne(driver)]
            if len(block)<threshold:
                block=train[train.driver_id.ne(driver)] if exclude else train
            cache[stamp]=DurationHistory(block.connection_h)
        histories.append((personal,cache[stamp]))
    return dict(case,history=histories)

def robustness_checks():
    samples=[]
    for site in eligible.itertuples(index=False):
        loc=site.location
        x=cases[loc]
        g=external[external.garage_id.eq(loc)]
        leave=other_users(g,site.cutoff_utc,x)
        group10=other_users(g,site.cutoff_utc,x,False,10)
        group40=other_users(g,site.cutoff_utc,x,False,40)
        for cap in GARAGE_LIMITS_KW:
            for variant,case,weight in [
                    ('Exclude current user from reference',leave,10),
                    ('Reference weight 5',x,5),('Reference weight 20',x,20),
                    ('Minimum group 10',group10,10),('Minimum group 40',group40,10)]:
                order=benefit_priority(case,VEHICLE_RATE_KW,0,prior_weight=weight)
                samples.append(dict(location=loc,garage_cap_kw=cap,policy=variant,**replay(case,cap,order)))
    return pd.DataFrame(samples)
if MODE=='raw' and RUN_EXTRAS:
    history_variants=robustness_checks()
    save(history_variants,'history_variants_by_site')
    history_summary=pool(history_variants,['garage_cap_kw','policy'])
    print(history_summary.round(3).to_string(index=False))
    save(history_summary,'history_variants')

_ev_completed = 13


# %% [markdown]
# ## 11. Report ranks, site influence and paired uncertainty
# Differences below are always first policy minus reference. Negative favours the first policy. For each horizon rank the proposed variant against the same five comparators, with tied ranks for equal values. All 2,048 sign assignments of the eleven paired site contributions are enumerated. The two-sided test concerns the equally weighted mean of the per-site changes under independent symmetric signs. It is exploratory. Bootstrap intervals are unadjusted and use the original whole-site draw order.

# %%
if globals().get("_ev_completed", 0) < 13:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 13
import numpy as np

from itertools import product

def paired_summary(data,contrasts):
    # Sign reversal is performed on paired site differences, not individual sessions.
    rng=np.random.default_rng(42)
    results=[]
    for cap,tab in data.groupby("garage_cap_kw"):
        sites=sorted(tab.location.unique())
        nsites=len(sites)
        assert nsites==11
        draws=rng.integers(nsites,size=(4000,nsites))
        signs=np.asarray(list(product([-1,1],repeat=nsites)),dtype=float)
        for first,reference in contrasts:
            def pick(name):
                z=tab.loc[tab.policy.eq(name)].set_index("location").sort_index()
                assert z.index.tolist()==sites
                return z
            a,b=pick(first),pick(reference)
            n=a.test_sessions.to_numpy()
            assert n.sum()==8643 and np.array_equal(n,b.test_sessions)
            for field,measure in [('missed_targets','miss rate (pp)'),('undelivered_kwh','kWh per 100')]:
                delta=(a[field]-b[field]).to_numpy(dtype=float)
                delta[np.abs(delta)<1e-7]=0
                per_site=100*delta/n
                test=np.abs(signs@per_site/nsites)
                p=float(np.mean(test>=abs(per_site.mean())-1e-10))
                estimate=100*delta.sum()/n.sum()
                boot=100*delta[draws].sum(axis=1)/n[draws].sum(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                base=b[field].to_numpy()
                drop=100*(delta.sum()-delta)/(n.sum()-n)
                pct=-100*(delta.sum()-delta)/(base.sum()-base)
                results.append(dict(cap=cap,policy=first,reference=reference,outcome=measure,
                    total_difference=delta.sum(),pooled=estimate,ci_low=lo,ci_high=hi,
                    sites_lower=int((delta<0).sum()),sites_tied=int((delta==0).sum()),
                    sites_higher=int((delta>0).sum()),equal_site_mean=per_site.mean(),
                    equal_site_signflip_p=p,loo_min=drop.min(),loo_max=drop.max(),
                    loo_reduction_min_pct=pct.min(),loo_reduction_max_pct=pct.max()))
    return pd.DataFrame(results)

if MODE=='raw' and RUN_EXTRAS:
    bases=[FIFO,EARLIEST,'Dynamic EED',SHORTEST,LLF]
    hs=[5,15,30,60,120]
    expanded=pd.concat([site_metrics,extra,history_variants,ablation_sites[ablation_sites.policy.ne(BENEFIT)]],ignore_index=True)
    assert not expanded.duplicated(['location','garage_cap_kw','policy']).any()
    assert (expanded.peak_kw<=expanded.garage_cap_kw+1e-7).all()
    full_outcomes=pool(expanded,['garage_cap_kw','policy'])
    save(full_outcomes,'all_policies')
    save(expanded,'all_policies_by_site')
    entries=[]
    for cap,g in full_outcomes.groupby('garage_cap_kw'):
        t=g.set_index('policy')
        for minutes in hs:
            label=f"Benefit {minutes} min"
            r=t.loc[label]
            q=t.loc[bases+[label]]
            vals={'cap':cap,'minutes':minutes,'missed':int(r.missed_targets),'kwh':r.undelivered_kwh}
            for ref,tag in [(EARLIEST,'static'),('Dynamic EED','dynamic')]:
                vals['difference_misses_'+tag]=int(r.missed_targets-t.loc[ref,'missed_targets'])
                vals['difference_kwh_'+tag]=r.undelivered_kwh-t.loc[ref,'undelivered_kwh']
            for metric,tag in [('missed_targets','misses'),('undelivered_kwh','energy')]:
                v=q[metric].round(6)
                vals[tag+'_rank']=int(v.rank(method='min')[label])
                vals[tag+'_best']=', '.join(v.index[v==v.min()])
            entries.append(vals)
    ranks=pd.DataFrame(entries)
    save(ranks,'delay_horizons')
    print(ranks.round(3).to_string(index=False))
    pairs=[(BENEFIT,k) for k in bases]+[('Dynamic EED',EARLIEST)]
    pairs+=[(f"Benefit {h} min",b) for h in hs for b in (EARLIEST,'Dynamic EED',BENEFIT)]
    pairs+=[(k,BENEFIT) for k in sorted(set(history_variants.policy)|set(ablation_sites.policy)-{BENEFIT})]
    ext_effects=paired_summary(expanded,pairs)
    save(ext_effects,'paired_site_inference')
    print(ext_effects.loc[ext_effects.policy.eq(BENEFIT)].round(4).to_string(index=False))
    for row in paired.itertuples():
        block=ext_effects.loc[ext_effects.cap.eq(row.garage_cap_kw)&ext_effects.policy.eq(BENEFIT)&ext_effects.reference.eq(row.baseline)]
        assert len(block)==2
        np.testing.assert_allclose(block[['pooled','ci_low','ci_high']].to_numpy(),
            [[row.miss_rate_change_pp,row.miss_rate_ci_low_pp,row.miss_rate_ci_high_pp],
             [row.energy_change_kwh_per_100,row.energy_ci_low_kwh_per_100,row.energy_ci_high_kwh_per_100]],rtol=0,atol=1e-8)
    assert np.allclose(ext_effects.loc[ext_effects.policy.eq("Benefit 60 min")&ext_effects.reference.eq(BENEFIT),"total_difference"],0)
    # Update the primary forest plot to include both additional comparators.
    chartrows=[]
    for (cap,ref),v in ext_effects[ext_effects.policy.eq(BENEFIT)].groupby(['cap','reference']):
        mm=v.loc[v.outcome.eq('miss rate (pp)')].iloc[0]
        ee=v.loc[v.outcome.eq('kWh per 100')].iloc[0]
        chartrows.append(dict(garage_cap_kw=cap,baseline=ref,miss_rate_change_pp=mm.pooled,
            miss_rate_ci_low_pp=mm.ci_low,miss_rate_ci_high_pp=mm.ci_high,
            energy_change_kwh_per_100=ee.pooled,energy_ci_low_kwh_per_100=ee.ci_low,energy_ci_high_kwh_per_100=ee.ci_high))
    save_chart(make_paired(pd.DataFrame(chartrows)),'EV_Paired_Effects')

_ev_completed = 14


# %% [markdown]
# ## 12. Export all derived tables and figures
# Retain run_metadata.json and the source code alongside the generated ZIP.

# %%
if globals().get("_ev_completed", 0) < 14:
    raise RuntimeError("This cell needs earlier steps. Run all cells from the top, starting with Section 0. In Colab choose Runtime > Run all.")
_ev_completed = 14

versions.update(bootstrap_seed=42,bootstrap_samples=4000,vehicle_kw=7.2,
    benchmark_run=MODE=="raw" and RUN_BENCHMARK,extras_run=MODE=="raw" and RUN_EXTRAS,
    all_listed_claims_match=bool(check.matches.all()))
(OUT/"run_metadata.json").write_text(json.dumps(versions,indent=2),encoding="utf-8")
(OUT/"sources.txt").write_text("Derived analysis of Åse Lekang Sørensen, Zenodo v2 (2024), doi:10.5281/zenodo.13896176. Overlap source if included: Mendeley Data v1 (2021), doi:10.17632/jbks2rcwyj.1. Both CC BY 4.0. See run_metadata.json for run mode and input checksums.",encoding="utf-8")
zfile=OUT.with_suffix(".zip")
with ZipFile(zfile,"w",ZIP_DEFLATED) as z:
    for path in sorted(OUT.rglob("*")):
        if path.is_file(): z.write(path,path.relative_to(OUT))
print("Created",zfile.name)
if DOWNLOAD_IN_COLAB:
    try:
        from google.colab import files
    except ImportError:
        pass
    else:
        files.download(str(zfile))

_ev_completed = 15
