import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from . import X, Y, MODELS, objective, find_minima, predict, train, loss, WEIGHT_INDICES


def main():
    parser = argparse.ArgumentParser(description='Сравнение методов оптимизации')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--penalty', type=float, default=0.1)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    if args.penalty <= 0:
        parser.error('--penalty должен быть больше нуля')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    minima = sorted(find_minima(), key=lambda row: row[1])
    with (out/'minima.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['z', 'f', 'iterations', 'lowest'])
        for i, row in enumerate(minima):
            writer.writerow([*row, i == 0])
    print('Минимумы (z, f, итерации):', minima)
    z = np.linspace(0, 1, 1000)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(z, objective(z), label='f(z)')
    for i, (point, value, _) in enumerate(minima):
        ax.scatter(point, value, label='Глобальный минимум' if i == 0 else 'Локальный минимум')
    ax.set(xlabel='z', ylabel='f(z)', title='Задача 1. Метод золотого сечения')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/'minimum.png', dpi=150); plt.close(fig)
    settings = [('gd', 12)] + [(m, b) for m in ('sgd','nesterov','adam') for b in (1,3,6)]
    rows = []
    grid = np.linspace(0, 2, 300)
    for penalty in (0., args.penalty):
        suffix = 'plain' if penalty == 0 else 'l2'
        for model in MODELS:
            fig_fit, ax_fit = plt.subplots(figsize=(8, 5))
            fig_loss, ax_loss = plt.subplots(figsize=(9, 5))
            ax_fit.scatter(X, Y, c='black', label='Данные', zorder=5)
            for method, batch in settings:
                p, history, updates = train(model, method, batch, args.epochs, penalty=penalty, seed=args.seed)
                sse = float(loss(model, p, X, Y))
                label = f'{method}, b={batch}'
                rows.append(dict(model=model, method=method, batch=batch, penalty=penalty, epochs=args.epochs,
                                 updates=updates, sse=sse, rmse=np.sqrt(sse/len(X)), objective=history[-1],
                                 weight_norm=np.linalg.norm(p[WEIGHT_INDICES[model]]), params=' '.join(f'{v:.10g}' for v in p)))
                ax_fit.plot(grid, predict(model, p, grid), label=label, alpha=.8)
                ax_loss.semilogy(np.arange(len(history)), np.maximum(history, 1e-16), label=label)
            for fig, ax, name, ylabel, xlabel in ((fig_fit,ax_fit,'fit','y','x'),(fig_loss,ax_loss,'loss','SSE + штраф','Эпоха')):
                ax.set(title=f'{model}: λ={penalty:g}', xlabel=xlabel, ylabel=ylabel)
                ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2); fig.tight_layout()
                fig.savefig(out/f'{name}_{model}_{suffix}.png', dpi=150); plt.close(fig)
            print(f'{model}, penalty={penalty:g}: готово', flush=True)
    with (out/'models.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print('Результаты:', out)


if __name__ == '__main__':
    main()
