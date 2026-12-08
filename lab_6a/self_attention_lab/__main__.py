import argparse
from pathlib import Path
import numpy as np
from . import parameter_counts, self_attention, softmax, softmax_jacobian


def main():
    parser = argparse.ArgumentParser(description='Задачи по самовниманию')
    parser.add_argument('--n', type=int, default=4)
    parser.add_argument('--d', type=int, default=3)
    parser.add_argument('--hidden', type=int)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    for name, value in parameter_counts(args.n, args.d, args.hidden).items():
        print(f'{name}: {value}')
    rng = np.random.default_rng(42)
    x = rng.normal(size=(args.d, args.n))
    weights = [rng.normal(size=(args.d, args.d)) for _ in range(3)]
    biases = [rng.normal(size=args.d) for _ in range(3)]
    p = np.eye(args.n)[:, rng.permutation(args.n)]
    y, a = self_attention(x, *weights, *biases)
    yp, ap = self_attention(x @ p, *weights, *biases)
    print('Ошибка эквивариантности:', np.max(np.abs(yp - y @ p)))
    print('Ошибка преобразования внимания:', np.max(np.abs(ap - p.T @ a @ p)))
    z = np.array([-3, 1, 100, 5, -1])
    jacobian = softmax_jacobian(z)
    print('Softmax:', softmax(z))
    print('Якобиан:')
    print(jacobian)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output / 'jacobian.csv', jacobian, delimiter=',', fmt='%.16e', header='z1,z2,z3,z4,z5', comments='')
    np.savetxt(args.output / 'softmax.csv', softmax(z)[None, :], delimiter=',', fmt='%.16e', header='y1,y2,y3,y4,y5', comments='')


if __name__ == '__main__':
    main()
