# AI CSV Analyst

A data analysis tool that accepts CSV files and provides three modes of analysis: automated exploratory data analysis, SQL querying, and natural language chat with chart generation.

## Features

**Auto EDA** -- On upload, generates column summaries, numeric statistics with skew detection, categorical frequency charts, histograms with mean markers, missing value report, and correlation heatmap with strongest pair highlights.

**SQL Query** -- Run SQL directly against the loaded CSV using DuckDB. Results display as a table. Select x/y columns from any result to render a bar, line, scatter, or pie chart inline.

**AI Chat** -- Ask questions in plain English. The assistant receives column names, types, and five sample rows, then returns text answers. It can request a chart by embedding a structured JSON block in its response, which the UI renders automatically.

## Architecture

```
CSV file  -->  Pandas DataFrame  -->  Streamlit UI
                                         |-- Plotly (EDA charts)
                                         |-- DuckDB (SQL queries)
                                         |-- Ollama / OpenAI API (chat)
```

Data never leaves your machine when using Ollama locally. For cloud deployment, a Direct API mode lets you point at any OpenAI-compatible endpoint.

## Tech Stack

Python 3.11, Streamlit, Pandas, Plotly, DuckDB, Ollama, OpenAI SDK.

## Setup

### Local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Make sure Ollama is running if you intend to use local models. Any model pulled into Ollama will appear in the sidebar dropdown. Cloud models hosted through Ollama (e.g. gemma4:31b-cloud) work as well, provided Ollama has the necessary credentials configured.

### Streamlit Cloud

1. Fork or push this repository to GitHub.
2. Log in to [Streamlit Cloud](https://streamlit.io/cloud) and create a new app pointing at the repository.
3. Set the Python version to 3.11 in the Advanced settings if needed (Streamlit Cloud defaults to 3.9 and up).
4. For chat to work on Streamlit Cloud, fill in the **Endpoint** and **API Key** fields in the sidebar with any OpenAI-compatible provider (OpenAI, Groq, Together, etc.). The Direct API mode activates automatically when an endpoint is provided.

## Configuration

All configuration happens through the sidebar:

- **Model dropdown** -- populated live from `ollama list`. Select any installed model.
- **Endpoint** -- optional. When filled, the app switches to an OpenAI-compatible client and routes chat through this URL.
- **API Key** -- required when Endpoint is set.

When both Endpoint and an Ollama model are configured, Endpoint takes priority.

## Project Structure

```
AI_CSV_Analyst/
  app.py              -- main application (three tabs: EDA, SQL, Chat)
  requirements.txt    -- Python dependencies
  sample_sales.csv    -- test dataset (22 rows, transactional sales)
  README.md
```

## Usage

1. Open the app. Upload a CSV file through the file uploader in the sidebar.
2. Use the **Auto EDA** tab to inspect column distributions, missing values, and correlations.
3. Use the **SQL Query** tab to write queries. Click any example pill to run it immediately. Visualize results with the chart controls below the table.
4. Use the **AI Chat** tab to ask questions about the data. Charts appear inline when the model requests them.

## Motivation

Built as a portfolio project demonstrating end-to-end data analysis tooling: CSV ingestion, automated statistics, interactive SQL, natural language querying, and dynamic chart rendering within a single-page application.
