# Лабораторная работа № 3 — линейная регрессия

Данные: `lipo.csv` (82 вещества, 24 дескриптора, целевой столбец logP). Названия веществ не используются как признаки.

## Установка и запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
python3 -m lipo_linear
```

Запуск из корня проекта. Параметры: `python3 -m lipo_linear --help`. Для другого файла укажи `--data /path/to/lipo.csv`, для другой папки результатов — `--output /path/to/results`. CSV лежит отдельно от установленного пакета; передай его путь при запуске из другой директории.

## Тесты

```bash
python3 -m unittest discover -s tests -v
```

## Сборка пакета

```bash
python3 -m pip install build
python3 -m build
python3 -m pip install dist/*.whl
python3 -m pip show lipo-linear-lab
```

В `dist/` появятся wheel (`.whl`) и архив исходного пакета (`.tar.gz`). Публикация в PyPI не требуется. `pip install -e .` использует исходники напрямую. При передаче wheel отдельно передай и `lipo.csv`.

## Результаты

Готовые результаты находятся в `results/`, выводы — в `REPORT.md`. Повторный запуск перезаписывает результаты.

## Интерфейс и алгоритм

```python
from lipo_linear import load_data, fit_ols

names, x, y = load_data("lipo.csv")
result = fit_ols(x, y)
print(result["b"], result["r2"])
```

`fit_ols` возвращает словарь оценок, остатков, метрик и 95%-х интервалов; `diagnostics` — тесты остатков и VIF. NumPy используется для линейной алгебры, SciPy — для распределений и статистических тестов; готовая модель регрессии не используется. `coefficients.csv` содержит все оценки, `residuals.csv` — остатки, `summary.csv` — метрики.
