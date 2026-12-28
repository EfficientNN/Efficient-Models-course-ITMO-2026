# Реализация Triton-ядер для INT4-квантизации весов и инференса LLM

[![Презентация](https://img.shields.io/badge/Презентация-Google_Slides-F9AB00?style=for-the-badge)](https://docs.google.com/presentation/d/1_2nXWTGnQ0cZiVqHUdxbO4203BnbsYNdHlmt2_EWc7Q/edit?usp=sharing)
[![Отчет](https://img.shields.io/badge/Отчет-Google_Docs-4285F4?style=for-the-badge)](https://docs.google.com/document/d/1hgcdbZJWPvUF8gCtjUHmVDy3GM1a309iEGLliB0PCj8/edit?usp=sharing)

Учебный проект курса **Efficient NN (ITMO, 2026)**. Работа охватывает весь путь от упаковки весов до инференса квантизованной *Llama-3.2-1B-Instruct*:

1. Квантизация FP16-весов в INT4 с упаковкой в INT8 или INT32.
2. Умножение BF16-активаций на упакованные INT4-веса.
3. Сравнение скорости matmul на формах линейных слоев Llama.
4. Реализация `QuantizedLinear` и замена линейных слоев модели.
5. Оценка скорости модели и perplexity на WikiText-2.

Квантизация уменьшает память для хранения весов. В проекте проверяется, как это изменение сочетается со скоростью вычислений и качеством модели. Ниже приведены реализация, команды запуска и результаты каждого этапа.

## Окружение и установка

Команды рассчитаны на Linux x86_64 с NVIDIA GPU и доступной CUDA. Эксперименты проведены на одной **Tesla T4, sm_75**. Для загрузки модели и корпуса нужен доступ к Hugging Face.

| Компонент | Сохраненные эксперименты |
| --- | --- |
| PyTorch | 2.11.0+cu130 |
| Triton | 3.6.0 |
| CUDA-сборка PyTorch | 13.0 |

Эти версии совпадают в ноутбуках всех пяти этапов. Для оценки WikiText-2 также сохранена версия Python 3.13.16. Основные зависимости закреплены в [requirement.txt](requirement.txt). Версии библиотек Hugging Face в нем выбраны для последующих запусков, их совпадение с исходными экспериментами не подтверждено. Дополнительные зависимости устанавливаются средствами pip.

Скачайте репозиторий, перейдите в его корневую папку и создайте отдельное окружение:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
python -m pip check
```

Файл зависимостей выбирает PyTorch для CUDA 13.0 из [официального индекса](https://download.pytorch.org/whl/cu130/torch/). Драйвер NVIDIA должен поддерживать эту сборку. Проверка окружения:

```bash
python - <<'PY'
import torch
import triton

assert torch.cuda.is_available()
print("torch:", torch.__version__, "triton:", triton.__version__)
print("CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))
PY
```

У T4 нет нативных BF16 Tensor Cores. На GPU с compute capability ниже 8 собственное ядро matmul переводит операнды в FP32. Обозначение BF16 в результатах относится к dtype параметров и активаций и не определяет точность всех внутренних операций baseline.

Все команды далее выполняются из корня репозитория. При запуске `python src/имя.py` каталог `src` автоматически доступен для локальных импортов.

## 1. Квантизация и упаковка весов

[quantize.py](src/quantize.py) реализует симметричную квантизацию FP16-матрицы. Поддерживаются общий масштаб и отдельный масштаб на строку. Масштаб равен `max(abs(W)) / 7`, для нулевых строк используется 1. Ядро вычисляет `floor(clamp(W * inv_scale, -8, 7) + 0.5)` и упаковывает два значения в INT8 либо восемь в INT32. Масштабы хранятся отдельно в FP32. Эталонные операции и проверка размера находятся в [utils.py](src/utils.py).

Проверки и бенчмарк:

```bash
python src/tests.py
python src/benchmark.py
```

Для матрицы `1024 x 1024` FP16-веса занимают 2097152 байта, упакованные INT4-веса - 524288 байт. Уменьшение ровно в 4 раза относится к матрицам без padding и без учета масштабов. Строки некратной длины дополняются нулями до границы слова.

Время квантизации и упаковки матрицы `4096 x 4096` на T4:

| Упаковка | Triton, мс | PyTorch-эталон, мс | Ускорение |
| --- | --- | --- | --- |
| INT8 | 1.0933 | 10.5895 | 9.7x |
| INT32 | 0.6574 | 8.3222 | 12.7x |

Время Triton-варианта включает вычисление масштаба средствами PyTorch.

## 2. Умножение с квантизованными весами

[matmul.py](src/matmul.py) вычисляет `X16 @ W4.T`. Входные активации имеют формат BF16, веса упакованы в INT8 или INT32. Распаковка выполняется внутри Triton-ядра. Суммы накапливаются в FP32, масштаб применяется перед записью результата в BF16. Полная деквантизованная матрица отдельно не создается. Размеры тайлов выбираются эвристикой по числу строк активаций, границы матриц обрабатываются масками.

В [tests.py](src/tests.py) результат сравнивается с `X.float() @ dequant(W).T`, включая некратные размеры и оба режима масштабирования. В [benchmark.py](src/benchmark.py) дополнительно сравниваются наивная деквантизация с PyTorch matmul и BF16 baseline:

```bash
python src/tests.py
python src/benchmark.py
```

Результаты для весов `4096 x 4096`, упаковка INT8:

| Строк активаций M | Triton INT4, мс | PyTorch naive, мс | BF16 baseline, мс |
| --- | --- | --- | --- |
| 1 | 1.5325 | 8.3390 | 0.1999 |
| 16 | 1.5146 | 8.9396 | 0.9081 |
| 2048 | 47.4712 | 44.0560 | 38.5750 |

На малых M объединенная распаковка и matmul быстрее наивного варианта. При M = 2048 это преимущество не сохраняется. BF16 baseline быстрее во всех трех случаях.

## 3. Сравнение matmul на формах Llama

[bench_llama.py](src/bench_llama.py) сравнивает INT4 и BF16 при `M = 128, 512, 2048`. Размеры весов заданы в [llama_shapes.py](src/llama_shapes.py): `q_proj` и `o_proj` - `2048 x 2048`, `k_proj` и `v_proj` - `512 x 2048`, `gate_proj` и `up_proj` - `8192 x 2048`, `down_proj` - `2048 x 8192`, `lm_head` - `128256 x 2048`.

```bash
python src/bench_llama.py
```

Бенчмарк использует случайные веса и активации, загрузка модели не требуется. Настройки: seed 0, упаковка INT8, масштаб на строку, 10 warm-up и 50 замеров через CUDA Events. Результат - медиана времени, квантизация выполнена до замера matmul. Таблицы выводятся в консоль.

Сводка по восьми типам матриц, включая `lm_head`:

| Строк активаций M | Средний BF16 / INT4 | Диапазон замедления INT4 по формам |
| --- | --- | --- |
| 128 | 0.56 | 1.34-2.70x |
| 512 | 0.61 | 1.23-2.76x |
| 2048 | 0.71 | 1.15-1.85x |

Средний коэффициент - арифметическое среднее отношений медианного времени BF16 к INT4 для каждой формы. На T4 собственный INT4 matmul уступил baseline на всех проверенных формах. При увеличении M средний разрыв сократился. Полные времена по слоям сохранены в [run_benchmarks.ipynb](notebooks/run_benchmarks.ipynb).

## 4. Квантизованный линейный слой и интеграция в Llama

[linear.py](src/linear.py) содержит `QuantizedLinear` и рекурсивную замену `nn.Linear`. Веса квантуются один раз и хранятся с масштабами как буферы. Во время forward ведущие измерения входа объединяются, активации приводятся к BF16, вызывается собственное ядро matmul. Затем добавляется bias, восстанавливаются форма и исходный dtype выхода.

[quantize_llama.py](src/quantize_llama.py) загружает `unsloth/Llama-3.2-1B-Instruct`, заменяет слои и выполняет проверочный forward:

```bash
python src/quantize_llama.py --pack-bits 8 --quantize-lm-head --skip-generate
```

В эксперименте заменены все 113 линейных слоев: семь проекций в каждом из 16 блоков и выходной `lm_head`. Использованы масштаб на строку и упаковка INT8. Embedding и остальные операции модели сохраняются.

| Вариант | Размер параметров и буферов |
| --- | --- |
| Исходная модель | около 2.47 GB |
| После замены Linear на INT4 | около 1.15 GB |

Это размер хранимых тензоров, без пика VRAM, активаций и временных буферов forward. Проверка интеграции вернула конечные logits формы `(1, 16, 128256)` в BF16.

Без `--quantize-lm-head` скрипт сохраняет выходной слой в исходном формате. `--per-tensor` выбирает общий масштаб. Для демонстрации генерации уберите `--skip-generate`, задайте `--prompt` и `--max-new-tokens`. Отдельное сравнение скорости генерации не проводилось.

## 5. Скорость модели и perplexity на WikiText-2

[evaluate_wikitext2.py](src/evaluate_wikitext2.py) сравнивает BF16 baseline и INT4-модель с заменой всех 113 Linear. Общие настройки: одна последовательность токенов, batch size 1, SDPA, seed 0, TF32 отключен.

Короткий запуск и полный эксперимент:

```bash
python src/evaluate_wikitext2.py --max-tokens 8192 --repeats 3 --output results/smoke
python src/evaluate_wikitext2.py --context-length 2048 --stride 512 --pack-bits 8 --warmup 3 --repeats 10 --output results/full
```

PPL считается на тестовой части `Salesforce/wikitext`, `wikitext-2-raw-v1`. Перекрывающиеся окна длиной до 2048 токенов с шагом 512 учитывают каждую из 289075 целей один раз. `PPL = exp(total_nll / targets)`.

После 3 warm-up выполняются 10 замеров полного forward каждой длины. Используются `time.perf_counter()` и синхронизация CUDA до и после forward. Подготовка данных, квантизация, прогрев и loss исключены из замера. KV-cache отключен, autoregressive generation не измеряется.

| Вариант | PPL | Forward 128, мс | Forward 512, мс | Forward 2048, мс |
| --- | --- | --- | --- | --- |
| BF16 | 11.4933 | 141.53 | 558.94 | 2810.55 |
| INT4 | 34.0775 | 236.30 | 910.95 | 4005.14 |

В таблице медианы времени. PPL выросла в 2.965 раза, время forward - в 1.43-1.67 раза. Результаты и настройки сохраняются в `results.json` и `summary.csv`.

## Ноутбуки и проверки

| Ноутбук | Содержимое |
| --- | --- |
| [efficient_nn_project.ipynb](notebooks/efficient_nn_project.ipynb) | Самодостаточная реализация, тесты и бенчмарки квантизации и matmul |
| [run_benchmarks.ipynb](notebooks/run_benchmarks.ipynb) | Тесты, бенчмарки на формах Llama и интеграция `QuantizedLinear` |
| [evaluate-wikitext2.ipynb](notebooks/evaluate-wikitext2.ipynb) | Проверки метрик, короткий и полный эксперимент WikiText-2, экспорт JSON и CSV |

Включите GPU и интернет. Для запуска с закрепленными зависимостями установите `requirement.txt` до импорта библиотек. После изменения уже импортированных пакетов перезапустите kernel. Jupyter/IPython предоставляется средой ноутбука. В `run_benchmarks.ipynb` задается каталог `REPO_DIR`, в `evaluate-wikitext2.ipynb` - `PROJECT`. Ячейки выполняются последовательно.

Тесты ядер запускаются командой `python src/tests.py` и требуют CUDA. Тесты расчета метрик можно запустить на CPU с PyTorch:

```bash
python -m unittest discover -s src -p 'test_evaluate_wikitext2.py' -v
```

## Выводы и воспроизводимость

Упаковка уменьшила размер квантуемых матриц в 4 раза. Ядра проверены относительно PyTorch-эталонов и интегрированы в модель. На T4 ускорение INT4 matmul и модели целиком не достигнуто, качество предсказания текста снизилось. Следующие шаги - профилирование операций, подбор конфигураций ядер, повторение экспериментов на GPU с нативным BF16 и отдельная проверка влияния квантизации `lm_head`.

Числа приведены из сохраненных outputs ноутбуков. Для сопоставления запусков нужны одинаковые GPU, ревизия весов, данные и настройки. `requirement.txt` проверен через pip без установки пакетов с выбором бинарных сборок Linux x86_64 / Python 3.13. Полный GPU-прогон с новым набором закрепленных версий еще не выполнялся.

## Источники

- [Triton](https://triton-lang.org/main/index.html) - реализация GPU-ядер.
- [PyTorch: Linear](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Linear.html) - исходный линейный слой.
- [Llama-3.2-1B-Instruct](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct) - модель, токенизатор и конфигурация линейных слоев.
- [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), [Merity et al., Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843) - текстовый корпус.
- [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity) - оценка с перекрывающимися окнами.
- [NVIDIA: Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) - ограничения типов вычислений на GPU.

## Авторы

- **Иванов Даниил** - квантизация и упаковка весов, ядро матричного умножения.
- **Кондауров Захар** - сравнение скорости matmul, квантизованный линейный слой и интеграция в Llama.
- **Матвиенко Даниил** - оценка скорости модели и perplexity на WikiText-2.
