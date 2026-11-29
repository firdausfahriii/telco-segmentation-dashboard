# Telco Customer Segmentation Dashboard

Dashboard Streamlit untuk segmentasi pelanggan Telco (data campuran numerik + kategorik) dengan algoritma K-Prototypes (Huang, 1997, 1998).

Fitur numerik (z-score): tenure, MonthlyCharges, TotalCharges
Fitur kategorik: 16 atribut (gender, Contract, InternetService, PaymentMethod, dll.)
Churn tidak dipakai untuk klasterisasi, hanya untuk memprofilkan segmen
Pemilihan k: elbow (cost) dan silhouette (jarak Huang, sampel 1.500)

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
