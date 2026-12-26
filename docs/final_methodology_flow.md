# 최종 연구 방법론 Flow

```text
Data Collection
↓
Quality Control
↓
Panel Construction (17 regions × 96 months)
↓
EDA
↓
Feature Engineering (lags, rolling statistics, RSESI/AMUG candidates)
↓
Time-aware Validation (Development: 2018~2023)
↓
Baseline / SARIMA / Ridge·ElasticNet·Boosted Tree
↓
Feature Set Ablation
↓
2024 Calibration and fixed conformal quantiles
↓
2025 Final Out-of-Time Test
↓
Uncertainty Evaluation
↓
Expected-Range Deviation Monitoring
↓
Regional Exploratory Typing
```

모델 선택은 Development에만 근거했다. 2024는 calibration, 2025는 완전히 분리된 Final Test로 사용했다. RSESI·AMUG·clustering은 최종 Ridge를 다시 선택하거나 수정하는 데 사용하지 않았다.
