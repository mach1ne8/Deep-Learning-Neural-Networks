import numpy as np

X = np.array([0.03, 0.19, 0.34, 0.46, 0.78, 0.81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([0.67, 0.85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])
MODELS = ('linear', 'quadratic', 'relu')
METHODS = ('gd', 'sgd', 'nesterov', 'adam')
WEIGHT_INDICES = {'linear': [0], 'quadratic': [0, 1], 'relu': [0, 1, 4, 5]}


def objective(z):
    return 1 - 0.5 * np.exp(-10 * (z - 0.65)**2) - 0.45 * np.exp(-50 * (z - 0.35)**2)


def golden_section(f, a, b, tol=1e-10, max_iter=1000):
    if not a < b or tol <= 0 or max_iter < 1:
        raise ValueError('Некорректные параметры поиска')
    r = (np.sqrt(5) - 1) / 2
    c, d = b - r * (b-a), a + r * (b-a)
    fc, fd = f(c), f(d)
    for iteration in range(1, max_iter + 1):
        if b-a <= tol:
            return (a+b)/2, iteration-1
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - r * (b-a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + r * (b-a)
            fd = f(d)
    raise RuntimeError('Достигнут лимит итераций')


def find_minima():
    grid = np.linspace(0.35, 0.65, 1001)
    values = objective(grid)
    brackets = [(grid[i-1], grid[i+1]) for i in range(1, len(grid)-1)
                if values[i] < values[i-1] and values[i] < values[i+1]]
    return [(z, float(objective(z)), steps) for a, b in brackets
            for z, steps in [golden_section(objective, a, b)]]


def initial_parameters(model):
    return np.array({'linear': [0., 0.], 'quadratic': [0., 0., 0.],
                     'relu': [1., 1., 0.1, -0.7, 0.6, -0.3, 0.5]}[model])


def predict(model, params, x):
    p = np.asarray(params)[..., :, None]
    x = np.asarray(x)
    if model == 'linear':
        return p[..., 0, :] * x + p[..., 1, :]
    if model == 'quadratic':
        return p[..., 0, :] * x**2 + p[..., 1, :] * x + p[..., 2, :]
    if model == 'relu':
        h1 = np.maximum(0, p[..., 0, :] * x + p[..., 2, :])
        h2 = np.maximum(0, p[..., 1, :] * x + p[..., 3, :])
        return np.maximum(0, p[..., 4, :] * h1 + p[..., 5, :] * h2 + p[..., 6, :])
    raise ValueError('Неизвестная модель')


def loss(model, params, x, y, penalty=0., scale=1.):
    residuals = predict(model, params, x) - y
    weights = np.asarray(params)[..., WEIGHT_INDICES[model]]
    return scale * np.sum(residuals**2, axis=-1) + penalty * np.sum(weights**2, axis=-1)


def numerical_gradient(model, params, x, y, penalty=0., scale=1., h=1e-5):
    params = np.asarray(params, dtype=float)
    shifts = h * np.eye(len(params))
    plus = loss(model, params + shifts, x, y, penalty, scale)
    minus = loss(model, params - shifts, x, y, penalty, scale)
    return (plus - minus) / (2*h)


def train(model, method='gd', batch_size=12, epochs=500, lr=None, penalty=0., seed=42):
    if model not in MODELS or method not in METHODS:
        raise ValueError('Неизвестная модель или метод')
    if not 1 <= batch_size <= len(X) or epochs < 1 or not np.isfinite(penalty) or penalty < 0:
        raise ValueError('Некорректные параметры обучения')
    if method == 'gd':
        batch_size = len(X)
    if lr is None:
        lr = {'gd': 0.003, 'sgd': 0.001, 'nesterov': 0.001, 'adam': 0.01}[method]
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError('Шаг должен быть положительным')
    p = initial_parameters(model)
    velocity = np.zeros_like(p)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    rng = np.random.default_rng(seed)
    history = [float(loss(model, p, X, Y, penalty))]
    updates = 0
    for _ in range(epochs):
        indices = np.arange(len(X)) if method == 'gd' else rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            batch = indices[start:start+batch_size]
            scale = len(X) / len(batch)
            point = p + 0.9 * velocity if method == 'nesterov' else p
            g = numerical_gradient(model, point, X[batch], Y[batch], penalty, scale)
            updates += 1
            if method == 'nesterov':
                velocity = 0.9 * velocity - lr * g
                p += velocity
            elif method == 'adam':
                m = 0.9*m + 0.1*g
                v = 0.999*v + 0.001*g*g
                p -= lr * (m/(1-0.9**updates)) / (np.sqrt(v/(1-0.999**updates)) + 1e-8)
            else:
                p -= lr*g
            if not np.all(np.isfinite(p)):
                raise RuntimeError('Расходимость обучения')
        history.append(float(loss(model, p, X, Y, penalty)))
    return p, np.array(history), updates
