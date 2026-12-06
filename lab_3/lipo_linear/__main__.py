import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

from . import FEATURES, load_data, fit_ols, diagnostics, write_csv


def main():
    parser = argparse.ArgumentParser(description="Линейная регрессия logP")
    parser.add_argument("--data", default="lipo.csv")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    names, x, y = load_data(args.data)
    m = fit_ols(x, y)
    d = diagnostics(x, m['residuals'])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'coefficients.csv', ['feature','b','se','t','p','ci95_low','ci95_high','standardized','vif'],
              zip(['intercept',*FEATURES], m['b'], m['se'], m['t'], m['p'], m['low'], m['high'], [float('nan'),*m['standardized']], [float('nan'),*d['vif']]))
    write_csv(out/'residuals.csv', ['substance','logP','predicted','residual'], zip(names,y,m['predicted'],m['residuals']))
    metrics = {k:m[k] for k in ('s2','s','r2','adjusted_r2','rmse','df','rank','f','f_p')}
    metrics.update({k:d[k] for k in ('shapiro_p','bp','bp_p')})
    metrics.update(n=len(y), k=x.shape[1])
    write_csv(out/'summary.csv',['metric','value'], metrics.items())
    for k,v in metrics.items():
        print(f'{k}: {v:.8g}')
    fig, ax = plt.subplots(figsize=(6,5))
    ax.scatter(y,m['predicted'],alpha=.75)
    lo,hi=min(y.min(),m['predicted'].min()),max(y.max(),m['predicted'].max())
    ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='Экспериментальный logP',ylabel='Расчётный logP',title='МНК: прогноз и наблюдения'); fig.tight_layout(); fig.savefig(out/'predictions.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,5)); ax.scatter(m['predicted'],m['residuals']); ax.axhline(0,color='black',linestyle='--'); ax.set(xlabel='Расчётный logP',ylabel='Остаток',title='Остатки МНК'); fig.tight_layout(); fig.savefig(out/'residuals.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,5)); stats.probplot(m['residuals'],dist='norm',plot=ax); ax.set(title='Q–Q график остатков',xlabel='Теоретические квантили',ylabel='Наблюдаемые остатки'); fig.tight_layout(); fig.savefig(out/'qq.png',dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
