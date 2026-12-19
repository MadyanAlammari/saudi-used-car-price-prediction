# Saudi Used-Car Price Prediction

Estimate a **historical advertised price in SAR** from vehicle specifications. The project compares a neural regressor with Ridge, Random Forest, and a median reference using five group-disjoint folds.

**[Try the live demo](https://madyanalammari.github.io/demos/saudi-car-prices/)** · [Portfolio](https://madyanalammari.github.io/) · [Evaluation report](release/evaluation.json)

## Recorded result

| Metric | Independent historical holdout |
| :--- | ---: |
| MAE | SAR 16,186 |
| RMSE | SAR 29,691 |
| R² | 0.8576 |
| Holdout records | 1,113 |

R² is **not classification accuracy**. MAE is an average absolute error, not a prediction interval or a guarantee for an individual vehicle.

![Holdout diagnostics](docs/holdout_diagnostics.png)

## What was built

- Inspected 8,248 source advertisements and retained 5,570 eligible modelling rows; 4,457 were reserved for development and 1,113 for final testing.
- Parsed price conventions, preserved missing numeric specifications for training-only preprocessing, removed redundant feature/price rows, and documented a mileage scope of at most 1,000,000 km.
- Kept identical specification groups together in the holdout and five-fold development splits. These fingerprints reduce duplicate leakage but do not uniquely identify physical vehicles.
- Fitted imputation, indicators, scaling, one-hot encoding, and target transformation inside the relevant training split only.
- Chose neural training epochs on separate internal stopping groups, then refitted each full fold before assessment.
- Selected the neural model by mean development-fold MAE (SAR 17,561) and refitted it on all development rows for 18 epochs before the recorded holdout evaluation.
- Exported the original PyTorch pipeline, a Streamlit app, and a static browser implementation of the **same fitted model**, checked for numerical prediction parity.

## Architecture

Prepared inputs → Dense(64) → ReLU → Dropout(0.10) → Dense(32) → ReLU → Dropout(0.10) → one standardized log-price output. Training uses AdamW and MSE; internal stopping and model selection use MAE in SAR. The notebook includes readable English documentation and inline explanations.

## Repository

| Path | Purpose |
| :--- | :--- |
| `notebooks/` | Executable, documented Colab notebook; training is not run automatically |
| `release/` | Original evaluated model, preprocessors, Streamlit source, schema and metrics |
| `web/` | Standalone browser demo and exported network/preprocessing parameters |
| `tools/` | Reproducible model export utilities |
| `tests/` | Synthetic inference fixtures and browser parity checks |

## Run the Python app

Use an environment compatible with the versions recorded in `release/evaluation.json` (including scikit-learn 1.6.1 for loading the preprocessing artifacts).

```bash
pip install -r requirements.txt
streamlit run release/app.py
```

For the static demo, serve the repository with `python -m http.server 8000`, then open `http://localhost:8000/web/`. Prediction runs locally in the browser; form entries are not uploaded to a server.

## Data and limitations

Source: [Saudi Arabia Used Cars Dataset by Turki Bintaleb](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset), collected from Syarah in 2021. Source archive SHA-256: `12063854b2bc9bde0f3ce494821cb8660b59ae7af2e1a623828cad79708f38ea`. Raw advertisements and listing links are not redistributed here; review the source terms before using or redistributing the dataset.

The target is an advertised price, not a confirmed sale price or today's market value. Mileage is treated as kilometres by explicit project assumption; the original source files do not state its unit. Rare models, unusual combinations and luxury vehicles can have large errors. Inputs within individual observed ranges can still be unfamiliar combinations. The app is a portfolio demonstration, not a vehicle appraisal.

The original holdout result remains frozen. Later development-only improvement trials are not presented as a new blind-test result and are not used by this demo.
