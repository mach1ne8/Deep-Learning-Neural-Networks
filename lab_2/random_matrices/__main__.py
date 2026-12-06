import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import generate_spacings, normalize_spacings, wigner, cdf_distance


TITLES = {'normal': 'Нормальное распределение', 'binary': 'Распределение ±1'}


def plot_spacings(spacings, size, distribution, output):
    upper = max(4, math.ceil(max(spacings) * 10) / 10 + 0.1)
    edges = [i / 10 for i in range(math.ceil(upper * 10) + 1)]
    x = [upper * i / 500 for i in range(501)]

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.hist(spacings, bins=edges, density=True, alpha=0.75, label='Эксперимент')
    ax.plot(x, [wigner(s) for s in x], linewidth=2, label='Догадка Вигнера')
    ax.set(title=f'{TITLES[distribution]}, {size}×{size} (N = {len(spacings)})',
           xlabel='Нормированное расстояние s', ylabel='Плотность вероятности')
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output / f'{distribution}_{size}.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Свойства случайных матриц')
    parser.add_argument('--count', type=int, default=2000, help='Количество матриц в каждом ансамбле')
    parser.add_argument('--seed', type=int, default=42, help='Начальное состояние генератора')
    parser.add_argument('--output', type=Path, default=Path('results'), help='Папка результатов')
    args = parser.parse_args()
    if args.count < 1000:
        parser.error('По заданию требуется не менее 1000 матриц в ансамбле')

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for distribution in ('normal', 'binary'):
        for size in (2, 4, 16):
            gaps = generate_spacings(size, distribution, args.count, args.seed)
            spacings = normalize_spacings(gaps)
            near_zero = sum(s < 0.1 for s in spacings) / len(spacings)
            zeros = sum(s < 1e-9 for s in gaps) / len(gaps)
            distance = cdf_distance(spacings)
            plot_spacings(spacings, size, distribution, args.output)
            rows.append([distribution, size, args.count, args.seed, mean(gaps),
                         mean(spacings), near_zero, zeros, distance])
            print(f'{distribution:6s} {size:2d}x{size:<2d} '
                  f'mean(s)={mean(spacings):.6f}  P(s<0.1)={near_zero:.4f}  D={distance:.4f}', flush=True)

    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['distribution', 'size', 'count', 'seed', 'mean_gap', 'mean_normalized',
                         'fraction_below_0.1', 'fraction_gap_below_1e-9', 'cdf_distance'])
        writer.writerows(rows)

    print(f'Результаты сохранены: {args.output.resolve()}')


if __name__ == '__main__':
    main()
