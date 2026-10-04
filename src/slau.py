import numpy as np
import pandas as pd


def solve_upper_triangular(n: int, matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    x = np.zeros(n)
    x[-1] = rhs[-1]
    for i in range(n - 2, -1, -1):
        x[i] = rhs[i] - np.dot(matrix[i, i + 1:], x[i + 1:])
    return x


def gaussian_elimination_no_pivot(n: int, matrix: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    rhs = matrix @ x_true
    for k in range(n):
        pivot = matrix[k, k]
        matrix[k, :] /= pivot
        rhs[k] /= pivot
        for i in range(k + 1, n):
            factor = matrix[i, k]
            if factor:
                matrix[i, k + 1:] -= matrix[k, k + 1:] * factor
                rhs[i] -= rhs[k] * factor
    return solve_upper_triangular(n, matrix, rhs)


def gaussian_elimination_pivot_by_column(n: int, matrix: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    rhs = matrix @ x_true
    for k in range(n):
        max_row = k + np.argmax(np.abs(matrix[k:, k]))
        if max_row != k:
            matrix[[k, max_row]] = matrix[[max_row, k]]
            rhs[[k, max_row]] = rhs[[max_row, k]]
        pivot = matrix[k, k]
        matrix[k, :] /= pivot
        rhs[k] /= pivot
        for i in range(k + 1, n):
            factor = matrix[i, k]
            if factor:
                matrix[i, k + 1:] -= matrix[k, k + 1:] * factor
                rhs[i] -= rhs[k] * factor
    return solve_upper_triangular(n, matrix, rhs)


def gaussian_elimination_pivot_by_row(n: int, matrix: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    rhs = matrix @ x_true
    perm = np.arange(n)
    for k in range(n):
        max_col = k + np.argmax(np.abs(matrix[k, k:]))
        if max_col != k:
            matrix[:, [k, max_col]] = matrix[:, [max_col, k]]
            perm[[k, max_col]] = perm[[max_col, k]]
        pivot = matrix[k, k]
        matrix[k, k:] /= pivot
        rhs[k] /= pivot
        for i in range(k + 1, n):
            factor = matrix[i, k]
            if factor:
                matrix[i, k + 1:] -= matrix[k, k + 1:] * factor
                rhs[i] -= rhs[k] * factor
    x_perm = solve_upper_triangular(n, matrix, rhs)
    x = np.empty(n)
    x[perm] = x_perm
    return x


def max_norm(error: np.ndarray) -> float:
    return np.max(np.abs(error))


def manhattan_norm(error: np.ndarray) -> float:
    return np.sum(np.abs(error))


def euclidean_norm(error: np.ndarray) -> float:
    return np.sqrt(np.sum(error ** 2))


def compute_error_norms(n: int, method) -> list:
    matrix = np.fromfunction(lambda i, j: 1 / (i + j + 1), (n, n))
    x_true = np.ones(n)
    x_computed = method(n, matrix.copy(), x_true)
    error = x_true - x_computed
    return [max_norm(error), manhattan_norm(error), euclidean_norm(error)]


def build_error_table(method) -> pd.DataFrame:
    sizes = range(3, 20, 4)
    columns = ['L infinity norm', 'L1 norm', 'L2 norm']
    data = [compute_error_norms(n, method) for n in sizes]
    return pd.DataFrame(data, columns=columns, index=sizes)


if __name__ == '__main__':
    pd.options.display.float_format = '{:.3e}'.format
    methods = {
        'Без выбора ведущего': gaussian_elimination_no_pivot,
        'С выбором по столбцу': gaussian_elimination_pivot_by_column,
        'С выбором по строке': gaussian_elimination_pivot_by_row,
    }
    for name, method in methods.items():
        print(f"\n {name} ")
        print(build_error_table(method))
