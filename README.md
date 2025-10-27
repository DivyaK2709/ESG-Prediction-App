<<<<<<< HEAD
# task1
interface of ionic
=======
# ESG-Prediction-App (CLI)

AI-Based ESG Performance Prediction (CLI version)

## Files
- train.py          : Train model and save `Model.pkl` + `Preprocessor.pkl`
- evaluate.py       : Evaluate saved model on a test split and print metrics
- predict.py        : Predict using saved model from a CSV or single JSON-like input
- utils.py          : Helper functions used by scripts
- requirements.txt  : pip dependencies
- company_esg_financial_dataset.csv : (You must supply this dataset)

## How to run (example)
1. Create virtual env and install deps:
   pip install -r requirements.txt

2. Train model:
   python train.py --data company_esg_financial_dataset.csv --model_out Model.pkl --prep_out Preprocessor.pkl --test_size 0.2

3. Evaluate:
   python evaluate.py --data company_esg_financial_dataset.csv --model Model.pkl --prep Preprocessor.pkl --test_size 0.2

4. Predict from CSV:
   python predict.py --input_csv sample_to_predict.csv --model Model.pkl --prep Preprocessor.pkl --out predictions.csv

5. Predict single example (commandline):
   python predict.py --single '{"CO2_Emissions":25000,"Energy_Use":90000,"Water_Consumption":3000,"Waste_Generation":200,"Revenue":2800000,"Net_Income":240000,"Industry":"Manufacturing","Region":"Asia"}' --model Model.pkl --prep Preprocessor.pkl

Notes:
- The code will detect an environmental target column (e.g., contains 'env' or 'environment'). If none exist,
  it will compute `env_composite` from available environmental indicators (co2, emission, energy, water, waste, ghg, carbon).
- The saved artifacts are `Model.pkl` and `Preprocessor.pkl` (joblib files).
>>>>>>> 52a77df (Initial ESG Prediction Project)
