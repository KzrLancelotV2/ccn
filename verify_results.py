"""Recompute saved summaries and paired intervals; no GPU or image download."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
E=R/'paper/evidence'
def equal(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)

# Held-out-class error hierarchy and corruption-level intervals.
raw=pd.concat([pd.read_csv(p) for p in sorted((R/'evidence/heldout').glob('*/scores.csv'))])
keys=['dataset','corruption','layer','method'];metrics=['mean_error','sd_error']
actual=raw.groupby(keys)[metrics].mean().sort_index()
saved=pd.read_csv(E/'v2/heldout_affine_families.csv').set_index(keys).sort_index()
equal(actual[metrics],saved[metrics])
summary=pd.read_csv(E/'v2/heldout_affine_summary.csv')
draws=np.random.default_rng(20261103).integers(15,size=(20000,15))
for row in summary.itertuples():
 block=actual.loc[row.dataset].xs(row.layer,level='layer')[row.metric].unstack('method').sort_index()
 y=block[row.method].to_numpy();delta=block.unchanged.to_numpy()-y
 equal([y.mean(),*np.quantile(y[draws].mean(1),[.025,.975]),delta.mean(),*np.quantile(delta[draws].mean(1),[.025,.975])],
       [row.error,row.low,row.high,row.error_reduction,row.delta_low,row.delta_high])

# Recompute all reported composition means/intervals from independent-unit values.
values=pd.read_csv(E/'composition_mechanism/unit_values.csv')
plot=pd.read_csv(E/'composition_mechanism/plot_values.csv')
keys=['dataset','scope','layer','level','method','metric']
groups=values.groupby(keys)
for row in plot.itertuples():
 part=groups.get_group(tuple(getattr(row,k) for k in keys)).sort_values('unit')
 # Original groupby sorts integer anchors numerically, corruption names lexically.
 if row.scope=='clean':part=part.assign(_unit=part.unit.astype(int)).sort_values('_unit')
 y=part.value.to_numpy();ix=np.random.default_rng(20261111).integers(len(y),size=(20000,len(y)))
 equal([y.mean(),*np.quantile(y[ix].mean(1),[.025,.975])],[row.mean,row.low,row.high])

# Check selected measured example against the full prespecified median-case panel.
examples=pd.concat([pd.read_csv(p) for p in sorted((R/'evidence/heldout').glob('*/examples.csv'))])
examples=examples.sort_values(['gain','dataset','corruption','fold','direction','anchor','channel'],kind='stable')
assert len(examples)==79200
mid=examples.iloc[(len(examples)-1)//2];chosen=pd.read_csv(E/'v2/composition_example.csv').iloc[0]
for key in ['source','matched','clean','corrupted','gain']:equal(mid[key],chosen[key])
assert chosen['rank']==39600 and chosen.panel_size==79200

report={'heldout_corruption_method_rows':len(actual),'heldout_summaries':len(summary),
        'composition_plotted_rows':len(plot),'median_example_panel':len(examples),
        'all_match':True}
(R/'generated').mkdir(exist_ok=True)
(R/'generated/result_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
