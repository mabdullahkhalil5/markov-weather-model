

<!-- START_LIVE_REPORT -->
## Live Weather Report — Multan

* **Last Updated:** 2026-12-20 15:19 PKT
* **Data Source Status:** Live (Open-Meteo API)
* **Current State ($v_0$):** **Cloudy** (22.8 °C)
* **Historical Training Size:** 4371 daily records
* **Rolling Prediction Accuracy:** Pending first actual observation

### Long-Run Stationary Distribution ($\pi$)
**Sunny:** 41.79% | **Cloudy:** 35.53% | **Rainy:** 22.69%

### 7-Day Markov Chain Forecast ($v_k = v_0 P^k$)
| Day | Sunny (%) | Cloudy (%) | Rainy (%) | Top Prediction |
| :---: | :---: | :---: | :---: | :---: |
| +1 | 23.8% | 56.2% | 20.0% | **Cloudy** |
| +2 | 33.7% | 42.2% | 24.0% | **Cloudy** |
| +3 | 38.1% | 37.7% | 24.2% | **Sunny** |
| +4 | 40.0% | 36.3% | 23.7% | **Sunny** |
| +5 | 40.9% | 35.8% | 23.3% | **Sunny** |
| +6 | 41.4% | 35.6% | 23.0% | **Sunny** |
| +7 | 41.6% | 35.6% | 22.9% | **Sunny** |

### Visuals
![Transition Matrix Heatmap](images/transition_heatmap.png)
![7-Day Forecast Probabilities](images/prediction_vs_actual.png)
<!-- END_LIVE_REPORT -->
