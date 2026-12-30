"""Paper-sized mechanism plots from audited saved values; no inference."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parents[1]
E = P / 'evidence/composition_mechanism'
F = P / 'figures/composition_mechanism'
F.mkdir(parents=True, exist_ok=True)
s = pd.read_csv(E / 'plot_values.csv')
c = pd.read_csv(E / 'paired_contrasts.csv')
assert json.loads((E / 'AUDIT.json').read_text())['audited_rows'] == 57600
levels = ['balanced', 'quarter', 'half', 'three_quarters', 'pure']
layers = ['bn1', 'layer2.1.bn1', 'layer3.2.bn2']
methods = ['source_bn', 'uniform_reference', 'ccn_estimated', 'ccn_true_prior']
labels = ['Overall source reference', 'Uniform class reference',
          'CCN: estimated proportions', 'CCN: true proportions (diagnostic)']
colors = ['#b65a32', '#7a8790', '#007f86', '#8162a9']
styles = ['-', ':', '-', '--']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': .6})
handles = [Line2D([0], [0], color=co, ls=st, marker='o', lw=1.5, ms=2.5, label=la)
           for co, st, la in zip(colors, styles, labels)]
for scope, metric, name, ylabel in [
    ('clean', 'false_update', 'clean_composition', 'Moment change'),
    ('corrupted', 'paired_transfer_error', 'corruption_attribution', 'Transferred-\nmoment error')]:
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.05), sharey='row')
    fig.subplots_adjust(left=.098, right=.993, top=.925, bottom=.285,
                        wspace=.16, hspace=.25)
    for row, ds in enumerate(['cifar10', 'cifar100']):
        sub = s[(s.dataset == ds) & (s.scope == scope) & (s.metric == metric)]
        assert len(sub) == 60
        for col, layer in enumerate(layers):
            ax = axes[row, col]
            for method, color, style in zip(methods, colors, styles):
                v = sub[(sub.layer == layer) & (sub.method == method)].set_index('level').loc[levels]
                assert np.all(v.low <= v['mean']) and np.all(v['mean'] <= v.high)
                x = v.dominant.to_numpy() * 100
                ax.plot(x, v['mean'], marker='o', ms=2.6, lw=1.5, color=color, ls=style)
                ax.fill_between(x, v.low, v.high, color=color, alpha=.10, lw=0)
            first = (7 / 64 if ds == 'cifar10' else 1 / 64) * 100
            ax.set_xticks([first, 25, 50, 75, 100], [f'{first:.1f}', '25', '50', '75', '100'])
            ax.tick_params(length=2.5, pad=2, labelsize=7)
            ax.set_xlim(first-4, 104)
            ax.set_ylim(0, sub.high.max() * 1.10)
            ax.grid(alpha=.17, lw=.5)
            ax.set_axisbelow(True)
            if row == 0: ax.set_title(['Early BN', 'Middle BN', 'Late BN'][col], fontsize=9, pad=4)
            if col == 0: ax.set_ylabel(('CIFAR-10' if row == 0 else 'CIFAR-100')+'\n'+ylabel, fontsize=8, labelpad=4)
    fig.supxlabel('Share of the most common class in the batch (%)', y=.165, fontsize=8)
    fig.legend(handles=handles, ncol=2, loc='lower center', bbox_to_anchor=(.54, .005),
               frameon=False, fontsize=7.7, handlelength=2.6, columnspacing=1.6)
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(F / (name+'.'+ext), dpi=220, bbox_inches='tight', pad_inches=.02)
    plt.close(fig)
audit = {'inputs': {n: hashlib.sha256((E/n).read_bytes()).hexdigest()
                   for n in ['plot_values.csv', 'paired_contrasts.csv', 'AUDIT.json', 'protocol.json']},
         'scope': 'Same values and intervals as the completed controlled diagnostic; paper-sized layout only.',
         'new_inference': False, 'settings_per_metric': 30,
         'figures': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in F.glob('*') if f.is_file()}}
(E / 'paper_plot_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
print('Rendered both mechanism figures from audited CSVs.')
