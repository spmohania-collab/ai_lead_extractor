# AI Lead Extractor — Web Scraper & Structured B2B Lead Intelligence

A Streamlit web application that scrapes company websites cleanly, extracts structured B2B lead intelligence using **Google GenAI SDK (`google-genai`)** with strict Pydantic JSON schemas, and exports the results to CSV.

## Features

- **Flexible URL Input**: Paste multiple website URLs (one per line) or upload a CSV of company URLs.
- **Clean Web Scraping**: Uses realistic browser `User-Agent` headers and timeout handling (`requests`), strips `<script>`, `<style>`, `<nav>`, `<header>`, `<footer>`, `<svg>`, and `<aside>` clutter (`BeautifulSoup`), and extracts core readable text.
- **Strict Pydantic JSON Extraction**: Forces Gemini (`gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.5-flash-lite` with automatic `503`/`429` fallback) to return structured JSON (`company_name`, `industry`, `core_service_offered`, `contact_email`, `phone_number`, `location`, `one_line_pitch`), marking `'N/A'` when any field is not explicitly present on the page.
- **Interactive Table & CSV Export**: View extracted leads in an interactive Streamlit data table and download them with one click (`extracted_leads.csv`).

## Project Structure

```text
ai_lead_extractor/
├── app.py             # Streamlit scraper, Gemini Pydantic extractor, and CSV exporter
├── requirements.txt   # Python dependencies
├── .gitignore         # Ignores .env, __pycache__/, *.csv, and secret files
└── README.md          # Project documentation
```

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch the app**:
   ```bash
   python -m streamlit run app.py --server.port 8503
   ```
3. Open `http://localhost:8503`, paste your Gemini API key (or set `GEMINI_API_KEY`), add URLs or upload a CSV, click **Extract Leads**, and download the results.
