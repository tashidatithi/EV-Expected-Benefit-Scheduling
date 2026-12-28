"""Run with the pinned dependencies. Accepts a run directory."""
import sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results')
def read(key):
    return pd.read_csv(root/(key+'.csv'))
covered=read('coverage')
assert len(covered)==11
assert tuple(covered[['completed_training','carry_in','later_arrivals']].sum())==(19969,45,8643)
assert read('source_audit').exact_overlap_matches.sum()==6679
assert read('development_summary').groupby('cohort').test_sessions.first().sort_values().tolist()==[373,1763]
d=read('all_policies_by_site')
assert d.peak_kw.le(d.garage_cap_kw+1e-7).all()
levels=['location','garage_cap_kw','policy']
assert not d.duplicated(levels).any()
assert d.groupby(levels[1:]).test_sessions.sum().eq(8643).all()
totals=d.groupby(levels[1:])[['missed_targets','undelivered_kwh']].sum()
for cap,expected in [(7.2,[2085,20794.437,2276,20659.521,2089,20831.313]),(14.4,[419,2607.324,506,2810.475,418,2602.075])]:
    policies=['Expected benefit','Dynamic EED','Exclude current user from reference']
    vals=totals.loc[cap].loc[policies].to_numpy().ravel()
    np.testing.assert_allclose(vals,expected,atol=1e-6,rtol=0)
for r in read('delay_horizons').itertuples():
    t=totals.loc[r.cap]
    x=t.loc[f'Benefit {r.minutes} min']
    np.testing.assert_allclose(x,[r.missed,r.kwh],atol=1e-6,rtol=0)
    for k,ref in [('static','Earliest estimated departure'),('dynamic','Dynamic EED')]:
        np.testing.assert_allclose(x-t.loc[ref],[getattr(r,'difference_misses_'+k),getattr(r,'difference_kwh_'+k)],atol=1e-6,rtol=0)
    a=t.loc[['First-come, first-served','Earliest estimated departure','Dynamic EED','Estimated least laxity','Shortest remaining charge']]
    assert tuple(1+(a<x-1e-6).sum())==(r.misses_rank,r.energy_rank)
tests=read('paired_site_inference')
for cap in (7.2,14.4):
    sub=d[d.garage_cap_kw==cap]
    amounts=sub.pivot(index='location',columns='policy',values='undelivered_kwh')
    n=sub.groupby('location').test_sessions.first()
    for ref in ('Earliest estimated departure','Dynamic EED'):
        diff=(100*(amounts['Expected benefit']-amounts[ref])/n).round(10)
        active=diff[np.abs(diff)>1e-8].to_numpy()
        vals=np.array([np.dot(sign,active) for sign in product([1,-1],repeat=len(active))])
        p=np.mean(abs(vals)>=abs(active.sum())-1e-7)
        row=tests[(tests.cap==cap)&(tests.policy=='Expected benefit')&(tests.reference==ref)&(tests.outcome=='kWh per 100')].iloc[0]
        assert np.isclose(row.equal_site_signflip_p,p)
        assert np.isclose(row.equal_site_mean,diff.mean())
assert len(read('sensitivity'))==12
assert read('manuscript_claim_checks').matches.all()
assert len(tests)==120
b=read('benchmark_summary')
assert (b.undelivered_kwh>=b.hindsight_floor_kwh-1e-6).all()
assert read('hindsight_site_bounds').shape[0]==22
print('Verified cohorts, all delay ranks and contrasts, key policy totals, site sign flips, peak power and hindsight bounds.')

# When an independent raw run is supplied, compare every table to the release.
reference=Path(__file__).resolve().with_name("results")
expected=sorted(reference.glob("*.csv"))
assert len(expected)==31, "The release should include 31 reference CSVs"
if root.resolve()!=reference:
    for f in expected:
        pd.testing.assert_frame_equal(pd.read_csv(root/f.name),pd.read_csv(f),
            check_dtype=False,check_exact=False,rtol=0,atol=1e-7,obj=f.name)
    print("All 31 CSV tables agree with the release within absolute tolerance 1e-7.")
