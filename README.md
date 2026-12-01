# Fall Monitor

Explainable fall detection from a waist-worn motion sensor. Upload a recording (or try a demo) and the app shows whether a fall happened, when, and **why** the model decided so.
Research prototype for an MSc project. Not a medical device.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Put it on GitHub
    git init
    git add .
    git commit -m "FallMonitor: explainable fall detection (Streamlit)"
    git branch -M main
    git remote add origin https://github.com/<your-username>/fall-monitor.git
    git push -u origin main
(Create the empty repository `fall-monitor` on github.com first. A public repository is the simplest for Streamlit Community Cloud.)

## Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** (or **New app**) and choose your `fall-monitor` repository.
3. Branch: `main`. Main file path: `app.py`.
4. Under **Advanced settings**, pick Python 3.12 (3.11 also works).
5. Click **Deploy**. The first start takes a few minutes while packages install.

If the app reports an XGBoost model-loading error, change `xgboost>=3.0` in `requirements.txt` to `xgboost==3.4.1` (the version used to train the model), commit, and push.

## Files
| File | Purpose |
|---|---|
| `app.py` | The whole application (processing, model, explanations, interface) |
| `requirements.txt` | Python packages |
| `model/xgb_model.json` | Trained XGBoost model (0.4 MB) |
| `demo/*.csv` | Six demo recordings from SisFall |
| `.streamlit/config.toml` | Theme and upload limit |

## Using your own data
CSV or TXT, one row per sample, **first six numeric columns**: acceleration x, y, z, then gyroscope x, y, z. A header is optional. Choose the units (SisFall raw counts, or g and deg/s) and the sampling rate in the app. Best results come from a sensor worn at the waist, like the training data. Recordings are limited to 15 minutes.

## About the model
- Trained on 31 of the 38 SisFall participants. The seven participants used in the demos (SA03, SA08, SA09, SA13, SA20, SE01, SE09) were never in training, so the demos are an honest test.
- Measured on unseen participants with continuous recordings: 99.4% of falls detected at 2.5 false alarms per hour (threshold 0.5); 98.4% at 1.25 per hour (threshold 0.99).
- Limits: falls were simulated, almost all by young adults, and only one older participant fell. Fall-like activities (rolling over while lying, collapsing into a chair, stumbling) cause most false alarms. Explanations show what the model relied on, not the cause of a fall.

## Data source
Sucerquia, A., Lopez, J. D., & Vargas-Bonilla, J. F. (2017). SisFall: A fall and movement dataset. *Sensors, 17*(1), 198. https://doi.org/10.3390/s17010198
Dataset page given in the paper: http://sistemic.udea.edu.co/investigacion/proyectos/english-falls/?lang=en
