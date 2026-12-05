import math
import unittest

from jacobi_method import jacobi


class TestJacobi(unittest.TestCase):
    def check_eigenpairs(self, matrix):
        values, vectors = jacobi(matrix)
        n = len(matrix)

        self.assertEqual(len(values), n)
        self.assertEqual(len(vectors), n)

        for j in range(n):
            vector = [vectors[i][j] for i in range(n)]
            for i in range(n):
                left = sum(matrix[i][k] * vector[k] for k in range(n))
                right = values[j] * vector[i]
                self.assertAlmostEqual(left, right, places=8)

            self.assertAlmostEqual(sum(x * x for x in vector), 1.0, places=8)

        for j in range(n):
            for k in range(j + 1, n):
                dot = sum(vectors[i][j] * vectors[i][k] for i in range(n))
                self.assertAlmostEqual(dot, 0.0, places=8)

    def test_matrix_2x2(self):
        values, _ = jacobi([[2, 1], [1, 2]])
        self.assertAlmostEqual(values[0], 1)
        self.assertAlmostEqual(values[1], 3)
        self.check_eigenpairs([[2, 1], [1, 2]])

    def test_matrix_3x3(self):
        matrix = [[4, 1, 1], [1, 3, 0], [1, 0, 2]]
        values, _ = jacobi(matrix)
        for actual, expected in zip(values, [1.4679111138, 2.6527036447, 4.8793852416]):
            self.assertAlmostEqual(actual, expected, places=8)
        self.check_eigenpairs(matrix)

    def test_diagonal_matrix(self):
        values, _ = jacobi([[5, 0, 0], [0, 3, 0], [0, 0, 1]])
        self.assertEqual(values, [1, 3, 5])

    def test_single_element(self):
        values, vectors = jacobi([[7]])
        self.assertEqual(values, [7])
        self.assertEqual(vectors, [[1]])

    def test_zero_matrix(self):
        values, _ = jacobi([[0, 0], [0, 0]])
        self.assertEqual(values, [0, 0])

    def test_nonsymmetric_matrix(self):
        with self.assertRaises(ValueError):
            jacobi([[1, 2], [3, 4]])

    def test_nonsquare_matrix(self):
        with self.assertRaises(ValueError):
            jacobi([[1, 2, 3], [4, 5, 6]])

    def test_nonfinite_element(self):
        with self.assertRaises(ValueError):
            jacobi([[math.inf, 0], [0, 1]])

    def test_numerical_overflow(self):
        with self.assertRaises(ValueError):
            jacobi([[0, 1e200], [1e200, 0]])

    def test_numerical_overflow(self):
        with self.assertRaises(ValueError):
            jacobi([[0, 1e200], [1e200, 0]])

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            jacobi([[1]], eps=0)
        with self.assertRaises(ValueError):
            jacobi([[1]], max_sweeps=0)

    def test_iteration_limit(self):
        matrix = [[4, 1, 1], [1, 3, 0], [1, 0, 2]]
        with self.assertRaises(RuntimeError):
            jacobi(matrix, eps=1e-30, max_sweeps=1)


if __name__ == "__main__":
    unittest.main()
