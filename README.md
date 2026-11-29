# Telco Customer Segmentation Dashboard

Streamlit dashboard that segments Telco customers with K-Means (tenure, monthly charges,
number of services) and shows churn behavior per segment.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
1. Push this folder to a GitHub repo.
2. Go to https://share.streamlit.io, connect the repo, set main file to `app.py`.

## Data
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv` – 7,043 customers, 21 columns.
