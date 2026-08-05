# AI CSV Analyst

Upload a spreadsheet. Get instant answers.

## What it does

Three ways to understand your data:

**Auto EDA** -- Upload a CSV file. The app automatically scans every column, spots patterns, highlights missing values, and draws charts. No clicks needed.

**SQL Query** -- Write simple questions about your data. Think "show me sales over 1000" or "total by region." Results appear as a table. Pick columns to turn them into a chart.

**AI Chat** -- Ask questions in plain English. "What is the average order value?" or "Which product sells the most?" The assistant reads your data and replies with numbers, comparisons, and charts.

## How it works

```
Your file --> App reads it --> You explore it
                                |-- Auto charts
                                |-- Search by SQL
                                |-- Ask in English
```

Everything runs on your machine. Your data stays with you.

## How to run

### On your computer

```bash
pip install -r requirements.txt
streamlit run main.py
```

Make sure Ollama is running if you want to use the AI Chat with local models.

### On the cloud (Streamlit Cloud)

1. Push this repo to GitHub.
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud), connect your GitHub, and point it at this repo.
3. In the Streamlit Cloud dashboard, go to Settings > Secrets and paste the content from your local `.streamlit/secrets.toml` file (or add your own API key, endpoint, and model name under `[nvidia]` section).
4. Deploy. The AI Chat works immediately. Optionally override endpoint, key, or model in the sidebar anytime.

## What you need

Python 3.9+, a browser, and a CSV file to analyze.

## Project files

```
AI_CSV_Analyst/
  main.py             -- entry point (sidebar + tabs)
  eda_tab.py          -- Auto EDA tab
  sql_tab.py          -- SQL Query tab
  chat_tab.py         -- AI Chat tab
  requirements.txt    -- what to install
  sample_sales.csv    -- sample data to try
  README.md
```
