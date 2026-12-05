from . import jacobi


def main():
    try:
        n = int(input("Размер матрицы: "))
        if n <= 0:
            raise ValueError("Размер матрицы должен быть положительным")

        matrix = []
        for i in range(n):
            row = list(map(float, input(f"Строка {i + 1}: ").split()))
            matrix.append(row)

        eigenvalues, eigenvectors = jacobi(matrix)

        print("\nСобственные числа:")
        for number in eigenvalues:
            print(f"{number:.10f}")

        print("\nСобственные векторы (по столбцам):")
        for row in eigenvectors:
            print(" ".join(f"{number: .10f}" for number in row))
    except (ValueError, RuntimeError, EOFError) as error:
        print("Ошибка:", error)


if __name__ == "__main__":
    main()
