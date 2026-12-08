# Детектор LLM-текстов

Python 3.10, Linux x86-64, CPU. Вход - UTF-8 JSONL с полями id и text, выход - CSV id,score,pred.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-inference.txt
.venv/bin/python predict.py --input sample_input.jsonl --output predictions.csv
```

[Веса](artifacts/submission.joblib), [датасет](data/corpus.parquet), [карточка данных](DATA_CARD.md), [отчёт](REPORT.md), [оценки для Common Crawl](cc_share.csv), [ТЗ](TASK.md).

## Проверка на публичной выборке

Положите public.parquet в корень проекта. [Материалы задания](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo)

```bash
.venv/bin/python -m pip install pandas==2.2.3 pyarrow==19.0.1
mkdir -p .tmp
.venv/bin/python -c 'import pandas as pd; pd.read_parquet("public.parquet", columns=["id", "text"]).to_json(".tmp/public.jsonl", orient="records", lines=True, force_ascii=False)'
.venv/bin/python predict.py --input .tmp/public.jsonl --output .tmp/public_predictions.csv
.venv/bin/python evaluate.py --labels public.parquet --predictions .tmp/public_predictions.csv
```

Прогон проверяет путь от входных данных до метрик. Для сравнения финальной модели используйте внефолдовые метрики, поскольку публичная разметка участвовала в её обучении.

## Воспроизведение исследования

Для генерации текстов и оценки судьёй нужен vLLM с Qwen3.6-35B-A3B. Пример запуска в отдельном окружении с GPU. [Установка и параметры Qwen](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#vllm)

```bash
vllm serve Qwen/Qwen3.6-35B-A3B --host 127.0.0.1 --port 8999 --max-model-len 8192 --reasoning-parser qwen3
```

При использовании готового сервера передайте его адрес и имя модели в --base-url и --model. Источники, версии и поля корпуса описаны в [карточке данных](DATA_CARD.md).

### Корпус и обучение

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python collect_m4.py
.venv/bin/python collect_crawl.py --crawls CC-MAIN-2021-39 --output data/sources --per-lang 80 --files 2 --records 3500 --seed 190
.venv/bin/python generate_pairs.py --delay 0.30
.venv/bin/python build_corpus.py
.venv/bin/python assets.py
.venv/bin/python train.py
```

Артефакт artifacts/detector.joblib содержит модели независимого сравнения. Их пороги выбираются по групповому валидационному сплиту. Публичные метки используются для отчётной оценки, адаптации отдельного предиктора и поправки долей Common Crawl. Сравнение на публичной выборке выполняет штатный evaluate.py.

### Финальная модель

```bash
.venv/bin/python train_submission.py --output artifacts/retrained.joblib
.venv/bin/python verify_runtime.py --model artifacts/submission.joblib --output results/submission/runtime.json
```

Вложенная кросс-валидация делит публичные документы по регистрируемым доменам. Метрики ансамбля и двух компонентов записываются в results/submission/.

### Сравнение и устойчивость

```bash
.venv/bin/python score_judge.py --input public.parquet --output results/judge_public.csv
.venv/bin/python score_judge.py --input data/corpus.parquet --split val test ood --output results/judge_corpus.csv
.venv/bin/python make_variants.py --delay 0.30
.venv/bin/python controls.py
.venv/bin/python code_eval.py --delay 0.30
.venv/bin/python score_judge.py --input data/variations.parquet data/code_ood.parquet --output results/judge_variations.csv
.venv/bin/python experiments.py benchmark --judge-public results/judge_public.csv --judge-corpus results/judge_corpus.csv --bootstrap 1000
.venv/bin/python experiments.py robustness --judge-corpus results/judge_corpus.csv --variations data/variations.parquet data/code_ood.parquet --judge-variations results/judge_variations.csv
.venv/bin/python experiments.py robustness --model artifacts/submission.joblib --output results/submission --variations data/variations.parquet data/code_ood.parquet
.venv/bin/python experiments.py logo --judge-corpus results/judge_corpus.csv
```

Судья сохраняет промежуточные скоры в results/judge_cache.jsonl. Повтор команды продолжает оценку. Промпт и версия модели входят в ключ кэша. Метрики, предсказания, разбор ошибок и результаты проверок лежат в results/.

### Оценка Common Crawl

```bash
.venv/bin/python collect_crawl.py --crawls CC-MAIN-2018-51 CC-MAIN-2019-51 CC-MAIN-2020-50 CC-MAIN-2021-49 --output data/crawl --per-lang 150 --files 3 --records 4000
.venv/bin/python collect_crawl.py --crawls CC-MAIN-2022-49 CC-MAIN-2023-50 CC-MAIN-2024-51 CC-MAIN-2025-51 CC-MAIN-2026-47 --output data/crawl --per-lang 150 --files 2 --records 2200 --prefix-bytes 3145728
.venv/bin/python prevalence.py --model results/submission/crawl_fold.joblib --public-predictions results/submission/crawl_calibration.csv --metadata results/submission/cc_metadata.json
```

Для Crawl используются модель первого внешнего фолда и её предсказания на отложенных доменах. cc_share.csv содержит сырые и скорректированные доли и границы 95%-го интервала. [Отчёт](REPORT.md)
