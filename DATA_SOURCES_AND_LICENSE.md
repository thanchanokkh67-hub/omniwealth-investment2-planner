# Data Provenance & Dataset Documentation (Multi-Asset Investment Analyzer)

## 1. Dataset Overview & License
This project uses two reproducible quantitative datasets generated via `Multi_Asset_ML_Project.ipynb` (`SEED = 42`) under an **Open Educational / Synthetic Data License**:

1. **`simulated_asset_returns.csv` (60 rows x 8 columns)**
   - **Time Horizon:** Monthly returns from `2022-01` to `2026-12` (5 years / 60 months).
   - **Asset Classes:** `Stocks`, `Bonds`, `Mutual Funds`, `Condominiums`, `Houses & Land`, `Luxury Bags & Jewelry`, `Amulets`, `Classic Cars`.
   - **Methodology:** Multivariate Normal Distribution (`np.random.multivariate_normal`) incorporating cross-asset correlation structure (`+0.75` Stocks/Mutual Funds, `+0.65` Condos/Houses & Land, `-0.15` Stocks/Bonds).
   - **Benchmark Sources:** Parameterized using historical annualized return and volatility ranges from S&P 500 Index, Bloomberg US Aggregate Bond Index, Bank of Thailand (BOT) Property Price Index, Knight Frank Luxury Investment Index (KFLII), and Art Market Research.

2. **`simulated_investor_profiles.csv` (1,000 rows x 6 columns)**
   - **Features:** `age` (22-67), `horizon` (1-15 years), `wealth_ratio` (0.05-0.75), `risk_tolerance` (1-5), `alt_interest` (1-5).
   - **Target Variable:** `target_plan` (`Plan A`, `Plan B`, `Plan C`, `Plan D`).
   - **Train/Test Split:** 80% Train (800 samples) / 20% Test (200 samples) with stratified sampling.
