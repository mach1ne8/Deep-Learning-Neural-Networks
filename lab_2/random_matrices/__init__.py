"""Исследование расстояний между собственными числами случайных матриц."""

import math
import random
from statistics import mean

from .jacobi import jacobi


def generate_matrix(size, distribution, rng):
    if type(size) is not int or size < 2:
        raise ValueError('Размер матрицы должен быть целым числом не меньше 2')
    if distribution == 'normal':
        sample = lambda: rng.gauss(0, 1)
    elif distribution == 'binary':
        sample = lambda: rng.choice((-1, 1))
    else:
        raise ValueError('Неизвестное распределение')

    a = [[sample() for _ in range(size)] for _ in range(size)]
    return [[a[i][j] + a[j][i] for j in range(size)] for i in range(size)]


def central_gap(eigenvalues):
    k = len(eigenvalues) // 2
    return eigenvalues[k] - eigenvalues[k - 1]


def generate_spacings(size, distribution, count=2000, seed=42):
    if type(count) is not int or count <= 0:
        raise ValueError('Количество матриц должно быть положительным целым числом')
    rng = random.Random(seed)
    gaps = []
    for _ in range(count):
        matrix = generate_matrix(size, distribution, rng)
        gaps.append(central_gap(jacobi(matrix)))
    return gaps


def normalize_spacings(gaps):
    if not gaps or any(not math.isfinite(gap) or gap < 0 for gap in gaps):
        raise ValueError('Нужен непустой набор конечных неотрицательных расстояний')
    average = mean(gaps)
    if average == 0:
        raise ValueError('Среднее расстояние равно нулю')
    return [gap / average for gap in gaps]


def wigner(s):
    return math.pi * s / 2 * math.exp(-math.pi * s * s / 4) if s >= 0 else 0.0


def cdf_distance(spacings):
    """Максимальное отличие эмпирической CDF от CDF Вигнера."""
    values = sorted(spacings)
    n = len(values)
    distance = 0.0
    for i, s in enumerate(values):
        theoretical = 1 - math.exp(-math.pi * s * s / 4)
        distance = max(distance, abs(i / n - theoretical), abs((i + 1) / n - theoretical))
    return distance
