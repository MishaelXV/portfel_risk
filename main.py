"""
Точка входа: запускает полную загрузку рыночных данных.

Что загружается:
  [1] G-кривая ЦБ РФ (NSS-параметры) → data/raw/yield_curve/zcyc_params.csv
  [2] Метаданные и купонные расписания ОФЗ → data/raw/bonds_meta/
  [3] Котировки ОФЗ → data/raw/bonds/
  [4] Котировки акций → data/raw/stocks/
  [5] Индексы IMOEX, RTSI → data/raw/indices/
  [6] Курсы USD/RUB, EUR/RUB → data/raw/fx/
  [7] Нефть Brent → data/raw/commodities/BRENT.csv

Запуск:
    python main.py

Ожидаемое время: 3–8 минут (зависит от скорости сети).
"""

import config
from data import cbr_loader, moex_loader, bonds_info


def main() -> None:
    print("=" * 60)
    print("portfel_risk — загрузка рыночных данных")
    print(f"Период: {config.START_DATE}  →  {config.END_DATE}")
    print("=" * 60)

    # 1. Кривая ставок ЦБ РФ
    print("\n[1/7] G-кривая ЦБ РФ (NSS-параметры)")
    cbr_loader.load_yield_curve(
        start=config.START_DATE,
        end=config.END_DATE,
        output_dir=config.DIR_YIELD_CURVE,
    )

    # 2. Метаданные ОФЗ (описание + расписание купонов)
    print("\n[2/7] Метаданные и купоны ОФЗ")
    bonds_info.load_all_bonds_info(
        tickers=config.OFZ_TICKERS,
        output_dir=config.DIR_BONDS_META,
    )

    # 3. Котировки ОФЗ
    print("\n[3/7] Исторические котировки ОФЗ")
    moex_loader.load_bond_prices(
        tickers=config.OFZ_TICKERS,
        start=config.START_DATE,
        end=config.END_DATE,
        output_dir=config.DIR_BONDS,
    )

    # 4. Котировки акций
    print("\n[4/7] Исторические котировки акций")
    moex_loader.load_stock_prices(
        tickers=config.STOCK_TICKERS,
        start=config.START_DATE,
        end=config.END_DATE,
        output_dir=config.DIR_STOCKS,
    )

    # 5. Биржевые индексы
    print("\n[5/7] Биржевые индексы (IMOEX, RTSI)")
    moex_loader.load_indices(
        tickers=config.INDEX_TICKERS,
        start=config.START_DATE,
        end=config.END_DATE,
        output_dir=config.DIR_INDICES,
    )

    # 6. Валютные курсы
    print("\n[6/7] Курсы валют (USD/RUB, EUR/RUB)")
    moex_loader.load_fx(
        tickers=config.FX_TICKERS,
        start=config.START_DATE,
        end=config.END_DATE,
        output_dir=config.DIR_FX,
    )

    # 7. Нефть Brent
    print("\n[7/7] Нефть Brent")
    moex_loader.load_brent(
        start=config.START_DATE,
        end=config.END_DATE,
        output_dir=config.DIR_COMMODITIES,
    )

    print("\n" + "=" * 60)
    print("Загрузка завершена. Данные сохранены в: data/raw/")
    print("=" * 60)


if __name__ == "__main__":
    main()
