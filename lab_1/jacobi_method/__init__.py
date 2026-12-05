"""Метод Якоби для действительных симметричных матриц."""

import math


def jacobi(matrix, eps=1e-20, max_sweeps=100):
    """Возвращает собственные числа и собственные векторы (по столбцам)."""
    try:
        eps = float(eps)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("eps должна быть положительным конечным числом") from error

    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps должна быть положительным конечным числом")
    if type(max_sweeps) is not int or max_sweeps <= 0:
        raise ValueError("max_sweeps должен быть положительным целым числом")

    try:
        a = [[float(value) for value in row] for row in matrix]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Матрица должна содержать только числа") from error

    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        raise ValueError("Матрица должна быть квадратной и непустой")

    for i in range(n):
        for j in range(n):
            if not math.isfinite(a[i][j]):
                raise ValueError("Элементы матрицы должны быть конечными")
            if not math.isclose(a[i][j], a[j][i], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Матрица должна быть симметричной")

    for i in range(n):
        for j in range(i + 1, n):
            a[i][j] = a[j][i] = a[i][j] / 2 + a[j][i] / 2

    v = [[float(i == j) for j in range(n)] for i in range(n)]

    def off_diagonal_error():
        try:
            error = 2 * sum(a[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        except OverflowError as exc:
            raise ValueError("Слишком большие элементы матрицы для вычисления") from exc
        if not math.isfinite(error):
            raise ValueError("Слишком большие элементы матрицы для вычисления")
        return error

    for _ in range(max_sweeps):
        if off_diagonal_error() < eps:
            break

        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if apq == 0:
                    continue

                tau = (a[q][q] / 2 - a[p][p] / 2) / apq
                t = (1 if tau >= 0 else -1) / (abs(tau) + math.hypot(1, tau))
                if t == 0:
                    raise RuntimeError("Недостаточная численная точность для поворота")

                c = 1 / math.sqrt(1 + t * t)
                s = t * c

                a[p][p] -= t * apq
                a[q][q] += t * apq
                a[p][q] = a[q][p] = 0.0

                for r in range(n):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq

                    vrp, vrq = v[r][p], v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
    else:
        if off_diagonal_error() >= eps:
            raise RuntimeError("Не удалось достичь заданной точности")

    if any(not math.isfinite(a[i][i]) for i in range(n)) or any(
        not math.isfinite(value) for row in v for value in row
    ):
        raise RuntimeError("Численное переполнение во время вычислений")

    if any(not math.isfinite(a[i][i]) for i in range(n)) or any(
        not math.isfinite(value) for row in v for value in row
    ):
        raise RuntimeError("Численное переполнение во время вычислений")

    order = sorted(range(n), key=lambda i: a[i][i])
    eigenvalues = [a[i][i] for i in order]
    eigenvectors = [[v[i][j] for j in order] for i in range(n)]
    return eigenvalues, eigenvectors
