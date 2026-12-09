Jordy Visser/
├── app.py
├── config.py
├── sp500_constituents.csv
├── download.pdf
├── Quality Minus Junk Factors Monthly.xlsx
├── Value and Momentum Everywhere Factors Monthly.xlsx
├── Betting_Against_Beta_Equity_Factors_Monthly.xlsx
├── parsers/                  (Your standalone parser scripts live here)
└── Code_Modules/
    ├── __init__.py           (Leave empty)
    ├── Data/
    │   ├── __init__.py       (Leave empty)
    │   ├── combine_data.py   (Place combine_data.py here)
    │   └── fetchers.py       (Place fetchers.py here)
    ├── Logic/
    │   ├── __init__.py       (Leave empty)
    │   └── signals.py        (Place signals.py here)
    ├── UI/
    │   ├── __init__.py       (Leave empty)
    │   ├── gates.py          (Place gates.py here)
    │   ├── dashboard.py      (Place dashboard.py here)
    │   ├── charts.py         (Place charts.py here)
    │   └── tre.py            (Place tre.py here - if you have it)
    └── Utilis/
        ├── __init__.py       (Leave empty)
        └── helpers.py        (Place helpers.py here)