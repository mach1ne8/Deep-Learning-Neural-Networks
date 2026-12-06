# Лабораторная работа № 4 — двухслойный перцептрон

Данные: `lipo.csv` (82 вещества, 24 дескриптора, целевой столбец logP). Названия веществ не используются как признаки.

## Установка и запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
python3 -m lipo_perceptron
```

Запуск из корня проекта. Параметры: `python3 -m lipo_perceptron --help`. Для другого файла укажи `--data /path/to/lipo.csv`, для другой папки результатов — `--output /path/to/results`. CSV лежит отдельно от установленного пакета; передай его путь при запуске из другой директории.

## Тесты

```bash
python3 -m unittest discover -s tests -v
```

## Сборка пакета

```bash
python3 -m pip install build
python3 -m build
python3 -m pip install dist/*.whl
python3 -m pip show lipo-perceptron-lab
```

В `dist/` появятся wheel (`.whl`) и архив исходного пакета (`.tar.gz`). Публикация в PyPI не требуется. `pip install -e .` использует исходники напрямую. При передаче wheel отдельно передай и `lipo.csv`.

## Результаты

Готовые результаты находятся в `results/`, выводы — в `REPORT.md`. Повторный запуск перезаписывает результаты.

## Интерфейс и параметры

```python
from lipo_perceptron import load_data, standardize, fit_perceptron, predict

_, x, y = load_data("lipo.csv")
mean, scale = standardize(x)
z = (x - mean) / scale
model = fit_perceptron(z, y, hidden=8)
print(model["iterations"], model["converged"])
print(predict(z, model["weights"]))
```

Основная модель — ручной градиентный спуск (NumPy). Matplotlib строит графики; scikit-learn используется только для сравнения.

```bash
python3 -m lipo_perceptron --eps 0.03 --delta 0.005 --max-iter 20000 --decay 0.0001 --seed 42
```

`delta` — порог нормы полного градиента, `decay` — коэффициент убывания скорости обучения; постоянный режим запускается всегда. Выполняются пять архитектур 24 → h → 1 и оба режима, на всей выборке и на одинаковом разбиении 65/17. Сходимость не гарантирована: по достижении лимита сохраняется последнее приближение и `converged=False`.

`models.csv` — ручные эксперименты, `sklearn.csv` — библиотечные, `linear.csv` — МНК, `importance.csv` — чувствительность, `predictions.csv` — прогнозы на полной выборке, `split.csv` — разбиение, `settings.csv` — настройки. `weights.npz` содержит параметры ручных моделей на полной выборке и статистики стандартизации. Ключи `8_constant_0`, `8_constant_1`, `8_constant_2`, `8_constant_3`, например, соответствуют W1, b1, w2, b2 модели h=8.
