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


def standardize(x):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    return mean, np.where(scale == 0, 1, scale)


def predict(x, weights):
    w1, b1, w2, b2 = weights
    return np.maximum(x @ w1 + b1, 0) @ w2 + b2


def loss_and_gradients(x, y, weights):
    w1, b1, w2, b2 = weights
    z = x @ w1 + b1
    h = np.maximum(z, 0)
    error = h @ w2 + b2 - y
    d = 2 * error / len(y)
    dh = (d[:, None] * w2) * (z > 0)
    gradients = (x.T @ dh, dh.sum(axis=0), h.T @ d, d.sum())
    return np.mean(error ** 2), gradients


def fit_perceptron(x, y, hidden, eps=0.03, delta=0.005, max_iter=20000,
                   decay=0.0, seed=42):
    """Полный градиентный спуск; критерий остановки — норма градиента MSE."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 2 or not len(x) or not x.shape[1] or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Некорректные X и y")
    if type(hidden) is not int or hidden <= 0 or type(max_iter) is not int or max_iter <= 0 or not np.isfinite([eps,delta,decay]).all() or eps <= 0 or delta <= 0 or decay < 0:
        raise ValueError("Некорректные параметры обучения")
    rng = np.random.default_rng(seed)
    weights = (rng.normal(0, np.sqrt(2/x.shape[1]), (x.shape[1],hidden)),
               np.zeros(hidden), rng.normal(0, np.sqrt(1/hidden), hidden), float(y.mean()))
    history = []
    for iteration in range(max_iter+1):
        loss, gradients = loss_and_gradients(x, y, weights)
        norm = np.sqrt(sum(np.sum(g*g) for g in gradients))
        if not np.isfinite(loss) or not np.isfinite(norm):
            raise RuntimeError("Градиентный спуск разошёлся")
        history.append(loss)
        if norm <= delta or iteration == max_iter:
            break
        step = eps / (1 + decay*iteration)
        weights = tuple(w-step*g for w,g in zip(weights,gradients))
    return dict(weights=weights, history=np.array(history), iterations=iteration,
                converged=bool(norm<=delta), gradient_norm=float(norm))


def metrics(y, predicted):
    mse = np.mean((y-predicted)**2)
    return dict(rmse=np.sqrt(mse), r2=1-mse/np.mean((y-y.mean())**2))


def feature_importance(x, weights):
    """Средний модуль производной по стандартизованному признаку."""
    w1,b1,w2,_ = weights
    gradient = ((x @ w1 + b1 > 0)*w2) @ w1.T
    return np.mean(np.abs(gradient), axis=0), np.mean(gradient, axis=0)
