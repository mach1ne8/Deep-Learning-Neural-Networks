import itertools
import math
import random
import unittest
from collections import Counter
from statistics import mean

from random_matrices import (generate_matrix, central_gap, generate_spacings,
                             normalize_spacings, wigner, cdf_distance)
from random_matrices.jacobi import jacobi


class TestRandomMatrices(unittest.TestCase):
    def test_jacobi(self):
        self.assertEqual(jacobi([[2, 1], [1, 2]]), [1, 3])
        self.assertEqual(jacobi([[5, 0], [0, 1]]), [1, 5])

    def test_jacobi_trace(self):
        matrix = generate_matrix(16, 'normal', random.Random(42))
        values = jacobi(matrix)
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(sum(values), sum(matrix[i][i] for i in range(16)), places=8)
        self.assertAlmostEqual(sum(x*x for x in values), sum(x*x for row in matrix for x in row), places=8)

    def test_symmetry(self):
        for distribution in ('normal', 'binary'):
            for n in (2, 4, 16):
                a = generate_matrix(n, distribution, random.Random(42))
                self.assertEqual(len(a), n)
                self.assertTrue(all(len(row) == n for row in a))
                self.assertTrue(all(a[i][j] == a[j][i] for i in range(n) for j in range(n)))

    def test_binary_values(self):
        a = generate_matrix(16, 'binary', random.Random(42))
        self.assertTrue(all(a[i][i] in (-2, 2) for i in range(16)))
        self.assertTrue(all(x in (-2, 0, 2) for row in a for x in row))

    def test_central_gap(self):
        self.assertEqual(central_gap([-5, -1, 2, 10]), 3)

    def test_normalization(self):
        self.assertAlmostEqual(mean(normalize_spacings([0, 2, 4])), 1.0)
        with self.assertRaises(ValueError):
            normalize_spacings([0, 0])

    def test_wigner(self):
        self.assertEqual(wigner(0), 0)
        self.assertEqual(wigner(-1), 0)
        self.assertAlmostEqual(wigner(1), math.pi / 2 * math.exp(-math.pi / 4))

    def test_binary_exact_distribution(self):
        gaps = []
        for a, b, c, d in itertools.product((-1, 1), repeat=4):
            gaps.append(central_gap(jacobi([[2*a, b+c], [b+c, 2*d]])))
        counts = Counter(round(x, 8) for x in gaps)
        self.assertEqual(counts, {0.0: 4, 4.0: 8, round(4*math.sqrt(2), 8): 4})
        self.assertAlmostEqual(mean(gaps), 2 + math.sqrt(2))

    def test_reproducibility(self):
        self.assertEqual(generate_spacings(4, 'normal', 10, 42),
                         generate_spacings(4, 'normal', 10, 42))

    def test_cdf_distance(self):
        self.assertEqual(cdf_distance([0, 0]), 1.0)

    def test_invalid_matrix(self):
        with self.assertRaises(ValueError):
            jacobi([[1, 2], [3, 4]])


if __name__ == '__main__':
    unittest.main()
