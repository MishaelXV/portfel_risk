# portfel_risk

Проект по оценке рыночного риска портфеля: загрузка данных, подготовка риск-факторов, анализ, оценка моделей, ценообразование, Monte Carlo VaR/ES и backtesting.

# Авторы: Хворенков М, Ханжин Г


## Структура проекта

```text
.
├── main.py                 # Этап 1: загрузка сырых рыночных данных
├── config.py               # Единая конфигурация: даты, тикеры, пути
├── processor.py            # Этап 2: очистка данных и построение риск-факторов
├── factor_analysis.py      # Этап 3: статистический анализ риск-факторов и PCA
├── model_fitting.py        # Этап 4: оценка GARCH и OU/Vasicek моделей
├── pricing.py              # Модели оценки инструментов и класс портфеля
├── run_pricing.py          # Этап 5: оценка стоимости инструментов и портфеля
├── monte_carlo.py          # Этап 6: Monte Carlo, VaR и Expected Shortfall
├── backtesting.py          # Этап 7: rolling backtesting VaR за 2025 год
├── data_quality_audit.py   # Аудит качества данных (опционально, после main.py)
├── shock_2022_plot.py      # Презентационный график рыночного шока 2022 года
├── make_presentation.py    # Генерация итоговой презентации PowerPoint (после всех этапов)
├── requirements.txt        # Зависимости проекта
│
├── data/                   # Данные и загрузчики
│   ├── __init__.py
│   ├── moex_loader.py      # Загрузка котировок акций, индексов и Brent через MOEX/Yahoo Finance
│   ├── cbr_loader.py       # Загрузка G-кривой ЦБ РФ
│   ├── fx_loader_cbr.py    # Загрузка официальных курсов USD/RUB и EUR/RUB из API ЦБ РФ
│   ├── bonds_info.py       # Загрузка описаний ОФЗ и купонных расписаний
│   ├── raw/                # Сырые данные после main.py (не в git)
│   │   ├── stocks/         # Котировки акций
│   │   ├── bonds/          # Котировки ОФЗ
│   │   ├── bonds_meta/     # Описания ОФЗ и купоны
│   │   ├── yield_curve/    # G-кривая ЦБ РФ
│   │   ├── indices/        # Индексы IMOEX и RTSI
│   │   ├── fx/             # USD/RUB и EUR/RUB
│   │   └── commodities/    # Brent
│   └── processed/          # Обработанные данные после processor.py
│       ├── all_risk_factors.csv      # Все риск-факторы в одной таблице
│       ├── stocks_returns.csv        # Доходности акций
│       ├── fx_returns.csv            # Доходности валют
│       ├── indices_returns.csv       # Доходности индексов
│       ├── brent_returns.csv         # Доходности Brent
│       ├── yield_curve_processed.csv # Выровненная G-кривая
│       ├── yield_changes.csv         # Изменения ставок
│       └── bonds_prices.csv          # Цены ОФЗ
│
├── reports/                # Все результаты расчетов
│   ├── statistics/         # Описательная статистика, корреляции, PCA, тесты
│   ├── models/             # Параметры и диагностика GARCH/OU моделей
│   ├── pricing/            # Состав портфеля, цены инструментов, точность оценки
│   ├── risk/               # Monte Carlo, P&L, VaR, ES
│   ├── backtesting/        # Пробои VaR и статистические тесты
│   └── figures/            # PNG-графики по всем этапам
│       ├── models/         # Диагностика моделей
│       ├── pricing/        # Графики ценообразования
│       ├── risk/           # Графики VaR/ES и сценариев
│       ├── backtesting/    # Графики backtesting
│       └── presentation/   # Финальные графики для презентации
```

## Пайплайн запуска

```bash
# Основной пайплайн
python main.py              # Этап 1: загрузка данных
python processor.py         # Этап 2: очистка и риск-факторы
python factor_analysis.py   # Этап 3: анализ и PCA
python model_fitting.py     # Этап 4: GARCH и OU/Vasicek
python run_pricing.py       # Этап 5: ценообразование
python monte_carlo.py       # Этап 6: Monte Carlo VaR/ES
python backtesting.py       # Этап 7: backtesting

# Дополнительно
python data_quality_audit.py  # Аудит качества данных (после main.py)
python shock_2022_plot.py     # График шока 2022
python make_presentation.py   # Генерация PowerPoint (после всех этапов)
```

`main.py` загружает данные из внешних источников (MOEX, Yahoo Finance, API ЦБ РФ), остальные этапы работают с локальными CSV и сохраняют результаты в `data/processed/` и `reports/`.
