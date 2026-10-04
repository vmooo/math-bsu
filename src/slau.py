import numpy as np
import pandas as pd


def back_substitution(n: int, matr: np.ndarray, f: np.ndarray) -> np.ndarray:
    x_found = np.zeros(n)
    x_found[n - 1] = f[n - 1]
    for i in range(n - 2, -1, -1):
        x_found[i] = f[i]
        for j in range(i + 1, n):
            x_found[i] -= matr[i, j] * x_found[j]
    return x_found


def gauss_elimination(n: int, matr: np.ndarray, x: np.ndarray) -> np.ndarray:
    f = matr @ x
    for k in range(n):
        diag = matr[k, k]
        matr[k, :] /= diag
        f[k] /= diag
        for i in range(k + 1, n):
            c = matr[i, k]
            if c:
                matr[i, k + 1:] -= matr[k, k + 1:] * c
                f[i] -= f[k] * c
    return back_substitution(n, matr, f)


def gauss_elimination_with_col_pivoting(n: int, matr: np.ndarray, x: np.ndarray) -> np.ndarray:
    f = matr @ x
    for k in range(n):
        max_row = k + np.argmax(np.abs(matr[k:, k]))
        if max_row != k:
            matr[[k, max_row]] = matr[[max_row, k]]
            f[k], f[max_row] = f[max_row], f[k]
        diag = matr[k, k]
        matr[k, :] /= diag
        f[k] /= diag
        for i in range(k + 1, n):
            c = matr[i, k]
            if c:
                matr[i, k + 1:] -= matr[k, k + 1:] * c
                f[i] -= f[k] * c
    return back_substitution(n, matr, f)


def gauss_elimination_with_row_pivoting(n: int, matr: np.ndarray, x: np.ndarray) -> np.ndarray:
    f = matr @ x
    perm = np.arange(n)
    for k in range(n):
        p = k + np.argmax(np.abs(matr[k, k:]))
        if p != k:
            matr[:, [k, p]] = matr[:, [p, k]]
            perm[k], perm[p] = perm[p], perm[k]
        diag = matr[k, k]
        matr[k, k:] /= diag
        f[k] /= diag
        for i in range(k + 1, n):
            c = matr[i, k]
            if c:
                matr[i, k + 1:] -= matr[k, k + 1:] * c
                f[i] -= f[k] * c
    x_perm = back_substitution(n, matr, f)
    x_found = np.empty(n)
    x_found[perm] = x_perm
    return x_found


def maximum_norm(e: np.ndarray) -> float:
    return np.max(np.abs(e))


def l1_manhattan_norm(e: np.ndarray) -> float:
    return np.sum(np.abs(e))


def l2_euclidean_norm(e: np.ndarray) -> float:
    return np.sqrt(np.sum(np.square(e)))


def compute_norms(n: int, method) -> list:
    matr = np.fromfunction(lambda i, j: 1 / (i + j + 1), (n, n))
    x_true = np.ones(n)
    x_found = method(n, matr.copy(), x_true)
    err = x_true - x_found
    return [maximum_norm(err), l1_manhattan_norm(err), l2_euclidean_norm(err)]


def result_table(method) -> pd.DataFrame:
    rows = range(3, 20, 4)
    cols = ['L infinity norm', 'L1 norm', 'L2 norm']
    values = []
    for n in rows:
        values.append(compute_norms(n, method))
    return pd.DataFrame(values, columns=cols, index=rows)


if __name__ == '__main__':
    pd.options.display.float_format = '{:.3e}'.format
    methods = {
        'Без выбора ведущего': gauss_elimination,
        'С выбором по столбцу': gauss_elimination_with_col_pivoting,
        'С выбором по строке': gauss_elimination_with_row_pivoting,
    }
    for name, m in methods.items():
        print(f"\n {name} ")
        print(result_table(m))
