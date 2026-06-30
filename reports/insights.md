# 🏆 Project Insights — Sports Score Prediction

## 1. Model Performance Summary

| Rank | Model | R² | RMSE |
|------|-------|----|----|
| 🥇 1 | Decision Tree | 0.7278 | ~16.2 |
| 🥈 2 | Linear Regression | 0.6648 | ~17.8 |
| 🥈 3 | Ridge Regression | 0.6648 | ~17.8 |
| 🥈 4 | Lasso Regression | 0.6648 | ~17.8 |

## 2. Top 5 Predictive Features (from Lasso)

1. `current_score` — Most important (weight: 32.58)
2. `balls_left` — Second most important (weight: 21.09)
3. `wickets_left` — Critical (weight: 8.65)
4. `crr` (current run rate) — Important (weight: 5.74)
5. `city_Mumbai` — Venue matters (weight: 2.45)

## 3. Key Takeaways

- **Non-linear models** are better for sports prediction
- **Feature engineering** matters more than algorithm choice
- **Sklearn validation** confirms scratch implementations work correctly
- **Lasso** is excellent for understanding feature importance

## 4. Real-World Applications

- Live score prediction for broadcasters
- Fantasy sports platform improvements
- Sports analytics and strategy
- Match outcome forecasting