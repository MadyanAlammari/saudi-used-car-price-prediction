# Saudi Used-Car Price Regression
Historical Saudi advertised-price modelling with five-fold group cross-validation and a reserved 20% group holdout.

## Recorded evaluation
Selected model: Neural network
Holdout metrics: {
  "MAE_SAR": 16186.417235231356,
  "RMSE_SAR": 29690.887397229722,
  "R2": 0.8575896102773892
}
See cross_validation_summary.csv and cross_validation_folds.csv for the five-fold candidate comparison.

## Run
Use Python 3.13.18 and the recorded dependencies:
pip install -r requirements.txt
streamlit run app.py

## Source and usage
https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset
Source archive SHA-256: 12063854b2bc9bde0f3ce494821cb8660b59ae7af2e1a623828cad79708f38ea
Review the source dataset's usage terms before redistributing its contents.
Raw advertisements are not included. This is a historical study, not a live valuation service.

## Limitations
- Historical 2021 advertisements, not current-market valuations or confirmed transactions.
- Only used vehicles with observed positive advertised prices were modelled.
- Observed mileage above 1,000,000 km is outside the modelling scope.
- Specification groups reduce duplicate leakage but cannot identify every relisted vehicle.
- Mileage is assumed to be in kilometres by project decision; the original files do not explicitly document the unit.
- Rare makes, unseen combinations, and inputs outside training coverage may be unreliable.
- The candidate set was fixed and no accuracy target was forced.