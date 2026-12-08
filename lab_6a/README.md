# Лабораторная работа 6a — самовнимание и softmax

Решение трёх задач: подсчёт параметров, проверка эквивариантности самовнимания и вычисление всех 25 производных softmax. Аналитические решения находятся в [REPORT.md](REPORT.md).

## Требования и запуск

Python 3.10+, NumPy. Из корня проекта:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
python3 -m self_attention_lab
```

Пример с другим числом векторов, их размерностью и шириной скрытого слоя:

```bash
python3 -m self_attention_lab --n 8 --d 4 --hidden 16
```

По умолчанию N=4, D=3, H=N·D, seed=42. `--output` задаёт каталог результатов (по умолчанию `results`). Программа выводит количество параметров, численную ошибку эквивариантности, softmax и его якобиан. В `results/` записываются `softmax.csv` и `jacobian.csv` (строки — y_i, столбцы — z_j).

## Публичный интерфейс

```python
from self_attention_lab import parameter_counts, softmax_jacobian

print(parameter_counts(4, 3))
print(softmax_jacobian([-3, 1, 100, 5, -1]))
```

- `parameter_counts(n, d, hidden=None)` — число обучаемых параметров Q/K/V и MLP, число элементов и обучаемых параметров матрицы внимания.
- `softmax(z, axis=-1)` — численно устойчивый softmax.
- `softmax_jacobian(z)` — матрица производных.
- `self_attention(x, wq, wk, wv, bq, bk, bv)` — возвращает выход и матрицу внимания; вход X имеет форму (D,N), векторы расположены по столбцам, веса имеют форму (D,D), смещения — (D,). Нет позиционных кодировок, масок или дополнительной выходной проекции.

## Тестирование

```bash
python3 -m unittest discover -s tests -v
```

Проверяются подсчёт параметров, устойчивость softmax, производные центральными разностями на умеренных аргументах, малые производные при насыщении и эквивариантность относительно перестановки.

## Сборка и установка пакета

```bash
python3 -m pip install build
python3 -m build
python3 -m pip install dist/*.whl
python3 -m pip show self-attention-lab
```

Сборка создаёт wheel и исходный архив в `dist/`. Editable-установка (`pip install -e .`) удобна для разработки; wheel можно передать другому человеку. Для публикации в PyPI отдельные действия не требуются в рамках лабораторной.

## Структура

- `self_attention_lab/__init__.py` — вычислительные функции.
- `self_attention_lab/__main__.py` — интерфейс запуска.
- `tests/test_attention.py` — автоматические тесты.
- `REPORT.md` — аналитический отчёт.
- `results/` — результаты запуска.
- `pyproject.toml` — метаданные пакета, `.gitignore` — исключения Git.
