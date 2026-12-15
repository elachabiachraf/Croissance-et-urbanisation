# Economic growth and urbanisation: what is the link?

*Croissance économique et urbanisation*: cross-country evidence from World Bank data (150+ countries, 1960-2023), a panel timing test and a time-series test on France.

**Stack:** Python (pandas, statsmodels, matplotlib)
**Methods:** correlation analysis, two-way fixed-effects panel regressions with clustered standard errors, Granger causality, ADF stationarity tests

## Question

Urbanisation and economic development move together. But does growth drive urbanisation, does urbanisation drive growth, or are both driven by something else? The answer depends on whether we look at **levels** or **rates**.

## Data

World Bank, World Development Indicators:
- urban population as a share of the total (`SP.URB.TOTL.IN.ZS`);
- GDP per capita in constant US$ (`NY.GDP.PCAP.KD`) and in PPP terms (`NY.GDP.PCAP.PP.KD`);
- population (`SP.POP.TOTL`).

Only UN member states with more than 1 million inhabitants are kept: micro-states are urban by construction. The raw CSV files are in `data/raw/`; `src/download_data.py` downloads them again.

## Results

### 1. In levels: a strong correlation

Across 150 countries in 2023, the urban share and log GDP per capita are strongly correlated (**r = 0.73**). Richer countries are more urban.

![Levels](results/figures/1_levels_urban_vs_income.png)

### 2. In rates: almost no correlation

Between 1990 and 2023, countries that urbanised faster did **not** grow much faster (**r = 0.22**, 148 countries). Sub-Saharan Africa urbanised as fast as East Asia (+14 points for the median country). Its median growth was only 1.0% a year, against 2.8% in East Asia: urbanisation without growth.

![Rates](results/figures/2_rates_urbanisation_vs_growth.png)

### 3. Timing: growth comes first

Five-year panel, 1970-2020: 1,235 observations, 154 countries.

```
dU(t) = a·dU(t-1) + b·dY(t-1) + country FE + period FE      b tests H1: growth → urbanisation
dY(t) = c·dY(t-1) + d·dU(t-1) + country FE + period FE      d tests H2: urbanisation → growth
```

- **Country fixed effects** compare each country with itself.
- **Period fixed effects** absorb global shocks such as the oil crises or 2008.
- **Standard errors** are clustered by country.
- **Coefficients** are standardised so that both directions can be compared.

| Direction | Effect (in SD) | p-value |
|---|---|---|
| H1: past growth → later urbanisation | **+0.069** | **0.02** |
| H2: past urbanisation → later growth | −0.006 | 0.90 |

![Timing test](results/figures/3_timing_test.png)

- **What the test shows:** past growth predicts later urbanisation; the reverse does not hold. The effect is small.
- **Robustness:** shifting the five-year grid by one to four years keeps H1 positive every time (p between 0.01 and 0.09). H2 is never significant (`results/tables/timing_test_robustness.csv`).
- **Limit:** this is predictive precedence in the Granger sense, not proof of causality. A third factor, such as industrialisation, can drive both, with growth simply showing up earlier in the data.

### 4. France: no robust link at the national level

Annual Granger tests on France, 1960-2023:
- **Growth:** stationary.
- **Annual change in the urban share:** not stationary (ADF p = 0.29). The UN series is interpolated between censuses, so it is very smooth.
- **Naive test:** on that non-stationary series, the test finds that "urbanisation causes growth" (p < 0.01). This is a spurious result.
- **Corrected test:** once the series is made stationary, nothing holds in either direction, except an isolated p = 0.03 at three lags.

| Urban series used | Growth → urbanisation (p, 1/2/3 lags) | Urbanisation → growth (p, 1/2/3 lags) |
|---|---|---|
| Annual change (non-stationary) | 0.47 / 0.60 / 0.88 | 0.00 / 0.01 / 0.02 |
| Change of the change (stationary) | 0.76 / 0.64 / 0.43 | 0.64 / 0.74 / 0.03 |

In a mature economy that is 80% urban, the question has moved below the national level, to the gaps between large cities and the rest of the country.

## Takeaways

1. **Levels:** urbanisation and income are strongly linked.
2. **Rates:** the link largely disappears; urbanising faster does not mean growing faster.
3. **Timing:** growth tends to come before urbanisation, not the reverse.
4. **France:** no robust national link remains.

## Run it

```bash
pip install -r requirements.txt
python src/analysis.py          # uses data/raw/, rebuilds results/
```

```
├── src/
│   ├── analysis.py          the four analyses and figures
│   └── download_data.py     downloads the WDI series
├── data/raw/                WDI series (CSV)
└── results/
    ├── tables/              correlations, timing test and robustness, France ADF and Granger
    └── figures/
```

---
Achraf El Achabi · Urban economics project, CY Cergy Paris Université · [LinkedIn](https://www.linkedin.com/in/achraf-el-achabi-a1bb6a311/)
