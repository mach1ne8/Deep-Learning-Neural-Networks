import csv
from pathlib import Path

import numpy as np

FEATURES = "RNH2 R2NH R3N ROPO3 ROH RCHO RCOR RCOOH RCOOR ROR RSO2NR RSR RF RCl RBr RSO2R C RINGS AROMATIC HBA1 HBA2 HBD PSA MR".split()


def load_data(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"Вещество", "logP", *FEATURES}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("В CSV отсутствуют необходимые столбцы")
        rows = list(reader)
    names = [row["Вещество"] for row in rows]
    try:
        x = np.array([[float(row[k]) for k in FEATURES] for row in rows])
        y = np.array([float(row["logP"]) for row in rows])
    except (TypeError, ValueError) as error:
        raise ValueError("Некорректные числовые данные") from error
    if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Пустая выборка или неконечные значения")
    return names, x, y


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def fit_ols(x, y, confidence=0.95):
    """МНК с константой, остатки, стандартные ошибки и интервалы."""
    from scipy.stats import t, f

    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Некорректные размеры или значения X, y")
    if not 0 < confidence < 1:
        raise ValueError("confidence должна быть между 0 и 1")
    n, k = x.shape
    df = n - k - 1
    if df <= 0 or k == 0:
        raise ValueError("Недостаточно наблюдений или признаков")
    a = np.column_stack((np.ones(n), x))
    b, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    if rank != k + 1:
        raise ValueError("Матрица регрессоров не имеет полного ранга")
    predicted = a @ b
    e = y - predicted
    sse = e @ e
    sst = np.sum((y - y.mean()) ** 2)
    if sst == 0:
        raise ValueError("Целевая переменная постоянна")
    s2 = sse / df
    r2 = 1 - sse / sst
    _, r = np.linalg.qr(a, mode="reduced")
    r_inv = np.linalg.solve(r, np.eye(k + 1))
    se = np.sqrt(s2 * np.sum(r_inv ** 2, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = b / se
        p = 2 * t.sf(abs(t_stat), df)
        f_stat = ((sst - sse) / k) / s2
    critical = t.ppf((1 + confidence) / 2, df)
    return dict(b=b, predicted=predicted, residuals=e, s2=s2, s=np.sqrt(s2),
                r2=r2, adjusted_r2=1-(1-r2)*(n-1)/df, rmse=np.sqrt(sse/n),
                df=df, rank=rank, se=se, t=t_stat, p=p, low=b-critical*se,
                high=b+critical*se, f=f_stat, f_p=f.sf(f_stat,k,df),
                standardized=b[1:]*x.std(axis=0)/y.std())


def diagnostics(x, residuals):
    from scipy.stats import shapiro, chi2

    n, k = x.shape
    a = np.column_stack((np.ones(n), x))
    e2 = residuals ** 2
    fitted = a @ np.linalg.lstsq(a, e2, rcond=None)[0]
    total = np.sum((e2-e2.mean())**2)
    bp = n * (1-np.sum((e2-fitted)**2)/total) if total else 0.0
    vif = []
    for j in range(k):
        target = x[:, j]
        other = np.delete(a, j+1, axis=1)
        error = target - other @ np.linalg.lstsq(other, target, rcond=None)[0]
        vif.append(np.sum((target-target.mean())**2)/np.sum(error**2))
    return dict(shapiro_p=shapiro(residuals).pvalue, bp=bp, bp_p=chi2.sf(bp,k), vif=np.array(vif))
