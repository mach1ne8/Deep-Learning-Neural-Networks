import numpy as np


def parameter_counts(n, d, hidden=None):
    if hidden is None:
        hidden = n * d
    if any(type(v) is not int or v < 1 for v in (n, d, hidden)):
        raise ValueError('Размеры должны быть положительными целыми числами')
    m = n * d
    return {
        'qkv': 3 * (d * d + d),
        'attention_entries': n * n,
        'attention_trainable': 0,
        'mlp': (m + 1) * hidden + (hidden + 1) * m,
    }


def softmax(z, axis=-1):
    z = np.asarray(z, dtype=float)
    exp = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return exp / exp.sum(axis=axis, keepdims=True)


def softmax_jacobian(z):
    y = softmax(z)
    if y.ndim != 1:
        raise ValueError('Ожидается один вектор')
    jacobian = -np.outer(y, y)
    for i in range(len(y)):
        jacobian[i, i] = y[i] * np.sum(np.delete(y, i))
    return jacobian


def self_attention(x, wq, wk, wv, bq, bk, bv):
    x = np.asarray(x, dtype=float)
    q = wq @ x + np.asarray(bq).reshape(-1, 1)
    k = wk @ x + np.asarray(bk).reshape(-1, 1)
    v = wv @ x + np.asarray(bv).reshape(-1, 1)
    attention = softmax(k.T @ q / np.sqrt(q.shape[0]), axis=0)
    return v @ attention, attention
