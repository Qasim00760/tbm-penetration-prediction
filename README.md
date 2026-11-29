# TBM Penetration Prediction

Predicts how deep the next stroke of a tunnel boring machine (TBM) will cut, from machine readings, rock quality and recent strokes, and flags strokes likely to be slow before they are bored. It is meant for tunnelling engineers planning daily progress; on sections of tunnel the model never saw, it is off by 0.72 mm/rev on average (R² 0.47) and catches slow strokes with ROC AUC 0.83.

## Live Demo

https://mq-tbm-penetration-prediction.streamlit.app/

## Tech Stack

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, openpyxl, Streamlit, Jupyter Notebook

## Getting Started

```bash
git clone https://github.com/Qasim00760/tbm-penetration-prediction.git
cd tbm-penetration-prediction
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501 and trains the models on first load from `data/tbm_strokes.xlsx`, a stroke log of 1,472 strokes from one TBM drive in 2016. The full analysis and model comparison are in `notebooks/tbm_penetration_prediction.ipynb`.

Scores come from leaving whole tunnel sections out (GroupKFold), not a random split, because neighbouring strokes are nearly identical and a random split lets the model copy answers. Advance speed and boring energy are left out as inputs because they are calculated from penetration.

## Environment Variables

None. The project does not use API keys or secrets. `.env.example` is included and explains this.

## Screenshots

![Streamlit app predicting the penetration of the next stroke](docs/screenshots/app.png)

## Project Structure

```
app.py          Streamlit app
src/            loading, cleaning, features, models and evaluation
notebooks/      full analysis and model comparison
data/           TBM stroke log (Excel)
reports/        exported tables and charts
```
