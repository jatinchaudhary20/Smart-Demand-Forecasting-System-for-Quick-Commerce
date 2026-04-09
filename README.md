# Q-Commerce Demand Forecasting

An end-to-end demand forecasting system designed to predict daily sku-level sales across multiple dark stores. This project helps optimize inventory management and reduce perishable wastage by ensuring accurate stock levels.

## Dataset
The model works on daily sales data (similar to Kaggle's Corporación Favorita Grocery forecasting dataset). It handles millions of rows mapping `store_id`, `item_id`, date, promotions, and units sold. 

If you don't have the huge raw files, you can run the generator script to create some synthetic dummy data to test the pipeline locally.

## Project Structure
```text
├── data/
│   ├── raw/             
│   └── processed/       
├── notebooks/           
├── src/                 
│   ├── data_prep.py     
│   ├── features.py      
│   ├── train.py         
│   └── inference.py     
├── api/
│   └── main.py          
├── dashboard/
│   └── app.py           
└── requirements.txt
```

## Features Used
- **Date components:** day of week, weekend flags, month, day.
- **Lags:** 1, 7, and 14-day sales lags to catch weekly purchase cycles.
- **Rolling averages:** 7-day and 14-day windows to identify short-term trends.

## Tech Stack
*   **Model:** LightGBM Regressor (chosen for its speed with high categorical cardinalities)
*   **Backend:** FastAPI
*   **Frontend:** Streamlit
*   **Data Processing:** Pandas, NumPy, Scikit-Learn

## How to run locally

1. Install deps:
```bash
pip install -r requirements.txt
```

2. Generate sample data & train the model:
```bash
export PYTHONPATH=$(pwd)
python src/train.py
```
*(This will output the trained lgbm model to `models/`)*

3. Start the API server:
```bash
uvicorn api.main:app --reload --port 8000
```

4. Run the Streamlit dashboard in a new terminal:
```bash
streamlit run dashboard/app.py
```
