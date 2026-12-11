# SPC Market Anomaly & Auditable RAG — Evaluation Benchmark Report

- **Calibration Profile:** `mc_v1_1_normal_iid` (`param_hash=66ae034cc65d`)
- **Peak Process RAM:** `241.6 MB` (Target: `< 512 MB`)

## 1. 10-Stock SPC Selectivity & Market-Crash Rejection (US + India NSE)
- **Total Monitored Stock-Days:** `3,900` across `10` equities
- **Aggregate Rule-1 Shock Selectivity:** `73` / `3,900` (`1.87%`)
- **Aggregate Primary Bundle Selectivity:** `125` / `3,900` (`3.21%`)
- **Shock-Episode Deduplication:** `156` daily alerts compressed into `90` episodes (`-42.3%` redundant triggers)
- **Market-Crash False-Alarm Suppression (Worst 5 Benchmark Days/Stock):** `7` raw return shocks reduced to `2` beta-adjusted SPC shocks (`71.4%` reduction)

| ticker       | exchange   | benchmark   |   monitored_days |   rule1_shocks |   rule1_pct |   primary_alerts |   primary_pct |   daily_alerts |   episodes |   high_crit_episodes |   crash_days_raw_shocks |   crash_days_spc_shocks |   latency_ms |
|:-------------|:-----------|:------------|-----------------:|---------------:|------------:|-----------------:|--------------:|---------------:|-----------:|---------------------:|------------------------:|------------------------:|-------------:|
| NVDA         | US         | ^GSPC       |              393 |              8 |        2.04 |               14 |          3.56 |             15 |          9 |                    8 |                       2 |                       1 |         1034 |
| AAPL         | US         | ^GSPC       |              393 |             12 |        3.05 |               17 |          4.33 |             18 |         11 |                   10 |                       1 |                       0 |         1365 |
| MSFT         | US         | ^GSPC       |              393 |              9 |        2.29 |               18 |          4.58 |             23 |         12 |                    8 |                       0 |                       0 |         1150 |
| JPM          | US         | ^GSPC       |              393 |              5 |        1.27 |                8 |          2.04 |              9 |          7 |                    5 |                       1 |                       0 |         1262 |
| IART         | US         | ^GSPC       |              393 |              6 |        1.53 |                9 |          2.29 |             12 |          6 |                    6 |                       0 |                       0 |         1227 |
| RELIANCE.NS  | NSE        | ^NSEI       |              387 |             10 |        2.58 |               12 |          3.1  |             16 |         11 |                   10 |                       1 |                       0 |         1136 |
| TCS.NS       | NSE        | ^NSEI       |              387 |              5 |        1.29 |                9 |          2.33 |             11 |          8 |                    5 |                       0 |                       0 |         1729 |
| INFY.NS      | NSE        | ^NSEI       |              387 |              8 |        2.07 |               17 |          4.39 |             22 |         11 |                    8 |                       0 |                       0 |         1161 |
| HDFCBANK.NS  | NSE        | ^NSEI       |              387 |              5 |        1.29 |               11 |          2.84 |             14 |          7 |                    4 |                       2 |                       1 |         1089 |
| ICICIBANK.NS | NSE        | ^NSEI       |              387 |              5 |        1.29 |               10 |          2.58 |             16 |          8 |                    6 |                       0 |                       0 |         1105 |

## 2. Live RAG Attribution, Citation Fidelity & Negative-Control Abstention
- **Evaluated Cases:** `20` completed (`10` positive shocks, `10` quiet negative controls, `0` errors)
- **Positive Shock Attribution Rate (`ATTRIBUTED` or `PARTIALLY_ATTRIBUTED`):** `9/10` (`90.0%`)
- **Quiet-Day Negative-Control Abstention Rate (`UNATTRIBUTED_ANOMALY`):** `3/10` (`30.0%`)
- **Mechanical Citation Fidelity (Exact URL + Strict Date Window + Verbatim Quote):** `20/20` (`100.0%`)
- **Guardrail Activity:** Layer 1 pre-LLM short-circuits = `0` (0 tokens) | Layer 2 dropped invalid citations = `6` | Layer 2 full downgrades = `1`
- **Latency & Shadow FinOps:** Mean retrieval = `2191 ms` | Mean LLM = `8093 ms` | Shadow unit cost = `$0.00308/triage` (`~$3.08` per 1,000 uncached triages; `$0.00` on cache hits)

| case_type        | ticker       | anchor_date   |   residual_sigma | attribution_status   | catalyst_category        |   verified_citations | layer1_bypass   |   layer2_drops |   estimated_cost_usd |
|:-----------------|:-------------|:--------------|-----------------:|:---------------------|:-------------------------|---------------------:|:----------------|---------------:|---------------------:|
| POSITIVE_SHOCK   | NVDA         | 2026-11-23    |             9.24 | ATTRIBUTED           | LEADERSHIP_GOVERNANCE    |                    3 | False           |              0 |            0.0031264 |
| POSITIVE_SHOCK   | AAPL         | 2026-11-04    |             3.7  | ATTRIBUTED           | EARNINGS_GUIDANCE        |                    2 | False           |              0 |            0.0026786 |
| POSITIVE_SHOCK   | MSFT         | 2026-11-04    |             3.73 | PARTIALLY_ATTRIBUTED | EARNINGS_GUIDANCE        |                    2 | False           |              0 |            0.0027486 |
| POSITIVE_SHOCK   | JPM          | 2026-01-13    |            -3.77 | ATTRIBUTED           | EARNINGS_GUIDANCE        |                    2 | False           |              0 |            0.0028132 |
| POSITIVE_SHOCK   | IART         | 2026-10-02    |            -8.62 | ATTRIBUTED           | EARNINGS_GUIDANCE        |                    3 | False           |              0 |            0.0030297 |
| POSITIVE_SHOCK   | RELIANCE.NS  | 2026-11-02    |             8.66 | ATTRIBUTED           | EARNINGS_GUIDANCE        |                    1 | False           |              1 |            0.0042956 |
| POSITIVE_SHOCK   | TCS.NS       | 2026-06-03    |            -5.67 | ATTRIBUTED           | MACRO_SECTOR_SPILLOVER   |                    1 | False           |              1 |            0.0036596 |
| POSITIVE_SHOCK   | INFY.NS      | 2026-06-19    |            -3.89 | ATTRIBUTED           | EARNINGS_GUIDANCE        |                    3 | False           |              0 |            0.0050109 |
| POSITIVE_SHOCK   | HDFCBANK.NS  | 2026-03-20    |            -3.62 | UNATTRIBUTED_ANOMALY | UNATTRIBUTED             |                    0 | False           |              2 |            0.0040406 |
| POSITIVE_SHOCK   | ICICIBANK.NS | 2026-11-06    |             2.33 | ATTRIBUTED           | MACRO_SECTOR_SPILLOVER   |                    2 | False           |              0 |            0.0039138 |
| NEGATIVE_CONTROL | NVDA         | 2026-07-29    |            -0.13 | PARTIALLY_ATTRIBUTED | MACRO_SECTOR_SPILLOVER   |                    2 | False           |              1 |            0.0032268 |
| NEGATIVE_CONTROL | AAPL         | 2026-11-19    |             0.13 | PARTIALLY_ATTRIBUTED | M_AND_A_CORPORATE_ACTION |                    2 | False           |              0 |            0.0027252 |
| NEGATIVE_CONTROL | MSFT         | 2026-10-16    |             0.24 | ATTRIBUTED           | EARNINGS_GUIDANCE        |                    2 | False           |              0 |            0.0025623 |
| NEGATIVE_CONTROL | JPM          | 2026-12-09    |             0.3  | PARTIALLY_ATTRIBUTED | LEADERSHIP_GOVERNANCE    |                    3 | False           |              0 |            0.0032202 |
| NEGATIVE_CONTROL | IART         | 2026-12-09    |            -0.32 | UNATTRIBUTED_ANOMALY | UNATTRIBUTED             |                    0 | False           |              0 |            0.0010884 |
| NEGATIVE_CONTROL | RELIANCE.NS  | 2026-12-04    |             0.19 | ATTRIBUTED           | ANALYST_RATING           |                    2 | False           |              1 |            0.0050242 |
| NEGATIVE_CONTROL | TCS.NS       | 2026-10-30    |             0.28 | ATTRIBUTED           | ANALYST_RATING           |                    1 | False           |              0 |            0.0022969 |
| NEGATIVE_CONTROL | INFY.NS      | 2026-11-03    |             0.02 | UNATTRIBUTED_ANOMALY | UNATTRIBUTED             |                    0 | False           |              0 |            0.0018818 |
| NEGATIVE_CONTROL | HDFCBANK.NS  | 2026-12-08    |             0.14 | PARTIALLY_ATTRIBUTED | LEADERSHIP_GOVERNANCE    |                    1 | False           |              0 |            0.0029755 |
| NEGATIVE_CONTROL | ICICIBANK.NS | 2026-12-09    |            -0.15 | UNATTRIBUTED_ANOMALY | UNATTRIBUTED             |                    0 | False           |              0 |            0.0012575 |
