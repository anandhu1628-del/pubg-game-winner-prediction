# 🎮 PUBG Game Winner Prediction

A machine learning project that predicts a player's **final placement percentile (`winPlacePerc`)** in a PUBG match from in-game statistics such as kills, damage, distance travelled, boosts and heals. The project includes a full exploratory data analysis and compares four regression models. A tuned **XGBoost** model performed best, with an **R² of 0.924**.

---

## 📌 Problem Statement

- **Task 1:** Prepare a complete data analysis report on the given data.
- **Task 2:** Build a predictive model for the win probability of a PUBG match, and identify the main factors that affect it.

---

## 📂 Dataset

- **File:** `pubg.csv`
- **Size:** 63,625 rows × 29 columns (63,624 after removing 1 incomplete row)
- **Target:** `winPlacePerc`, the final placement as a value from **0.0** (last place) to **1.0** (winner)

| Feature group | Columns |
|---|---|
| Combat | `assists`, `damageDealt`, `DBNOs`, `headshotKills`, `kills`, `killStreaks`, `longestKill`, `roadKills`, `teamKills` |
| Survival | `boosts`, `heals`, `revives` |
| Movement | `walkDistance`, `rideDistance`, `swimDistance`, `vehicleDestroys` |
| Items | `weaponsAcquired` |
| Match context | `matchType`, `matchDuration`, `maxPlace`, `numGroups`, `killPlace` |
| Player ranking | `killPoints`, `rankPoints`, `winPoints` |
| Identifiers | `Id`, `groupId`, `matchId` |

---

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, joblib
- **Environment:** Jupyter Notebook / Google Colab

---

## 🔄 Project Workflow

1. **Basic checks:** shape, data types, summary statistics and unique values
2. **Data cleaning:** dropped 1 row with missing values, and removed the identifier columns (`Id`, `groupId`, `matchId`)
3. **Exploratory data analysis:** target distribution, histograms and boxplots of gameplay features, match type analysis, scatter plots against the target, a correlation heatmap, outlier checks and a pairplot
4. **Feature engineering:**
   - dropped `killPoints`, `rankPoints` and `winPoints` (possible data leakage) and `numGroups`
   - applied a log transform (`log1p`) to 9 right-skewed features
   - label-encoded `matchType` (16 categories)
5. **Model building:** 80/20 train-test split, trained 4 regression models
6. **Hyperparameter tuning:** GridSearchCV for XGBoost, RandomizedSearchCV for Random Forest
7. **Model saving and testing:** saved the tuned model and encoder with joblib, then predicted on a sample player

---

## 📊 Key EDA Insights

- **Target:** `winPlacePerc` is spread across the full 0 to 1 range (mean 0.47, median 0.46), which suits regression.
- **Skewed features:** `kills`, `damageDealt`, `walkDistance`, `boosts` and `heals` are strongly right-skewed. Most players get few kills, while a few get many.
- **Match types:** squad modes dominate. `squad-fpp` makes up 39.6% of rows, `duo-fpp` 22.4% and `squad` 14.1%. Event modes (crash, flare, normal) together make up under 1%.
- **Strongest predictors:** `walkDistance`, `kills`, `damageDealt` and `boosts` all correlate positively with placement. Players who move more, fight more and use more boosts survive longer.
- **Leakage risk:** the ranking columns (`killPoints`, `rankPoints`, `winPoints`) were removed before modelling.

---

## 🤖 Model Performance

Test set: 12,725 rows (20%)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **XGBoost (tuned)** | **0.0606** | **0.0852** | **0.9237** |
| XGBoost | 0.0606 | 0.0852 | 0.9236 |
| Random Forest (tuned) | 0.0647 | 0.0916 | 0.9117 |
| Random Forest | 0.0650 | 0.0921 | 0.9108 |
| Gradient Boosting | 0.0677 | 0.0946 | 0.9058 |
| Linear Regression | 0.0996 | 0.1314 | 0.8181 |

**Best model:** tuned XGBoost (`learning_rate=0.05`, `max_depth=6`, `n_estimators=400`, `subsample=0.8`). It explains about **92%** of the variation in final placement, and its predictions are off by about **6 percentile points** on average.

---

## 🔮 Making Predictions

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("tuned_xgboost_model.pkl")
le = joblib.load("matchType_label_encoder.pkl")

player = pd.DataFrame([{
    "assists": 2, "boosts": 3, "damageDealt": 250.0, "DBNOs": 1,
    "headshotKills": 0, "heals": 2, "killPlace": 40, "kills": 2,
    "killStreaks": 1, "longestKill": 50.0, "matchDuration": 1500,
    "matchType": "squad-fpp", "maxPlace": 100, "revives": 0,
    "rideDistance": 300.0, "roadKills": 0, "swimDistance": 0.0,
    "teamKills": 0, "vehicleDestroys": 0, "walkDistance": 1200.0,
    "weaponsAcquired": 5
}])

# Same preprocessing as training
player["matchType"] = le.transform(player["matchType"])
for col in ["kills", "damageDealt", "walkDistance", "rideDistance",
            "swimDistance", "boosts", "heals", "DBNOs", "longestKill"]:
    player[col] = np.log1p(player[col])

print(model.predict(player)[0])   # ≈ 0.586, i.e. better placed than about 59% of players
```

---

## 📁 Repository Structure

```
├── Game_Winner_Prediction.ipynb     # EDA, preprocessing, model training and tuning
├── pubg.csv                         # Dataset
├── tuned_xgboost_model.pkl          # Saved best model (optional)
├── matchType_label_encoder.pkl      # Saved encoder for matchType (optional)
└── README.md
```

---

## ▶️ How to Run

```bash
git clone https://github.com/anandhu1628-del/pubg-game-winner-prediction.git
cd pubg-game-winner-prediction
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib jupyter
jupyter notebook Game_Winner_Prediction.ipynb
```

In Google Colab, upload `pubg.csv` to the session before running the notebook.

> Note: the Random Forest tuning step takes about 5 minutes.

---

## 🚀 Future Improvements

- Add match-level features, such as a player's kills or distance relative to others in the same match
- Engineer features like total distance, headshot rate and kills per minute
- Show feature importance and SHAP values to explain the model's predictions
- Try LightGBM or CatBoost and compare
- Deploy the model as a web app with Streamlit

---

## 🙋 Author

**Anandhu**
- GitHub: [anandhu1628-del](https://github.com/anandhu1628-del)
