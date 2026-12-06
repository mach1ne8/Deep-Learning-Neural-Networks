import math


def jacobi(matrix, eps=1e-20, max_sweeps=100):
    """Возвращает отсортированные собственные числа симметричной матрицы."""
    a = [list(map(float, row)) for row in matrix]
    n = len(a)
    if not n or any(len(row) != n for row in a):
        raise ValueError('Матрица должна быть квадратной и непустой')
    if not math.isfinite(eps) or eps <= 0 or max_sweeps <= 0:
        raise ValueError('Некорректные параметры точности')
    for i in range(n):
        for j in range(n):
            if not math.isfinite(a[i][j]) or a[i][j] != a[j][i]:
                raise ValueError('Матрица должна быть конечной и симметричной')

    def off_diagonal_error():
        return 2 * sum(a[i][j] * a[i][j] for i in range(n) for j in range(i + 1, n))

    for _ in range(max_sweeps):
        error = off_diagonal_error()
        if not math.isfinite(error):
            raise ValueError('Численное переполнение')
        if error < eps:
            return sorted(a[i][i] for i in range(n))

        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if apq == 0:
                    continue
                tau = (a[q][q] / 2 - a[p][p] / 2) / apq
                t = math.copysign(1.0, tau) / (abs(tau) + math.hypot(1, tau))
                if t == 0:
                    continue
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

    if off_diagonal_error() < eps:
        return sorted(a[i][i] for i in range(n))
    raise RuntimeError('Метод Якоби не достиг заданной точности')
