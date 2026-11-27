import os
from urllib.parse import urlparse

from bs4 import BeautifulSoup
import pandas as pd
import requests
import streamlit as st
from google import genai
from pydantic import BaseModel, Field

GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-4-argon", "gemini-3.5-flash-lite"]
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "svg", "aside", "iframe"]
MAX_PAGE_CHARS = 15000


class CompanyLead(BaseModel):
    company_name: str = Field(description="Official company name or 'N/A' if not explicitly present")
    industry: str = Field(description="Primary industry/sector or 'N/A' if not explicitly present")
    core_service_offered: str = Field(description="Core product or service offered, or 'N/A'")
    contact_email: str = Field(description="Explicitly listed contact email address, or 'N/A'")
    phone_number: str = Field(description="Explicitly listed phone number, or 'N/A'")
    location: str = Field(description="Headquarters or office location/city/country, or 'N/A'")
    one_line_pitch: str = Field(description="Concise one-line value proposition from the page, or 'N/A'")


st.set_page_config(
    page_title="AI Lead Extractor",
    page_icon="🎯",
    layout="wide",
)


def normalize_url(raw: str) -> str:
    """Ensure URL has an http/https scheme."""
    url = raw.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if not parsed.scheme:
        return f"https://{url}"
    return url


def parse_urls_from_inputs(urls_text: str, uploaded_csv) -> list[str]:
    """Collect deduplicated URLs from the text area and optional uploaded CSV."""
    urls: list[str] = []
    for line in urls_text.splitlines():
        norm = normalize_url(line)
        if norm:
            urls.append(norm)

    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
        if not df.empty:
            url_col = next(
                (c for c in df.columns if c.strip().lower() in {"url", "urls", "website", "domain", "link"}),
                df.columns[0],
            )
            for val in df[url_col].dropna().astype(str):
                norm = normalize_url(val)
                if norm:
                    urls.append(norm)

    return list(dict.fromkeys(urls))


def scrape_clean_text(url: str, timeout: int = 15) -> str:
    """Fetch a webpage with realistic browser headers and strip navigation/script clutter."""
    resp = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    body_text = " ".join(soup.get_text(separator=" ").split())
    combined = f"Page Title: {title}\n\n{body_text}".strip() if title else body_text
    if not combined:
        raise ValueError("No readable text extracted from page.")
    return combined[:MAX_PAGE_CHARS]


def extract_lead_with_gemini(
    api_key: str,
    url: str,
    page_text: str,
    primary_model: str,
) -> tuple[CompanyLead, str]:
    """Extract structured CompanyLead JSON from cleaned webpage text with 503/429 fallback."""
    system_instruction = (
        "You are a precise B2B lead research analyst. "
        "Extract company details strictly from the provided webpage text. "
        "If any field (especially contact_email, phone_number, location, etc.) is NOT explicitly present "
        "in the text, you MUST output 'N/A' for that field. Never guess, fabricate, or extrapolate."
    )

    prompt = (
        f"Source URL: {url}\n\n"
        f"Cleaned Webpage Text:\n{page_text}\n\n"
        "Extract the structured lead fields strictly matching the JSON schema."
    )

    client = genai.Client(api_key=api_key)
    candidates = [primary_model] + [m for m in GEMINI_MODELS if m != primary_model]
    last_exc: Exception | None = None

    for model_name in candidates:
        try:
            interaction = client.interactions.create(
                model=model_name,
                system_instruction=system_instruction,
                input=prompt,
                response_mime_type="application/json",
                response_format=CompanyLead.model_json_schema(),
                store=False,
                timeout=25.0,
            )
            lead = CompanyLead.model_validate_json(interaction.output_text)
            return lead, model_name
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            if "503" in err_str or "429" in err_str or "service_unavailable" in err_str or "rate" in err_str.lower():
                continue
            raise

    assert last_exc is not None
    raise last_exc


def main() -> None:
    st.title("AI Lead Extractor")
    st.caption(
        "Scrape company websites cleanly, extract structured B2B lead intelligence via Gemini "
        "with strict Pydantic JSON schemas, and export results to CSV."
    )

    with st.sidebar:
        st.header("Extractor Configuration")
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste your Gemini API key...",
        )
        selected_model = st.selectbox(
            "AI Model (auto-fallback on 503/429)",
            options=GEMINI_MODELS,
            index=0,
        )
        urls_text = st.text_area(
            "Website URLs (one per line)",
            placeholder="https://example.com\nhttps://another-company.io",
            height=150,
        )
        uploaded_csv = st.file_uploader(
            "Or Upload CSV of Company URLs",
            type=["csv"],
        )

    effective_api_key = api_key_input.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    target_urls = parse_urls_from_inputs(urls_text, uploaded_csv)

    st.write(f"**Queued URLs:** `{len(target_urls)}`")

    if st.button("Extract Leads", type="primary"):
        if not effective_api_key:
            st.warning("Please paste your Gemini API key in the sidebar.")
        elif not target_urls:
            st.warning("Please enter at least one website URL or upload a CSV in the sidebar.")
        else:
            rows: list[dict] = []
            progress = st.progress(0.0, text="Starting lead extraction...")
            for idx, url in enumerate(target_urls, start=1):
                progress.progress(idx / len(target_urls), text=f"Processing ({idx}/{len(target_urls)}): {url}")
                try:
                    clean_text = scrape_clean_text(url)
                    lead, used_model = extract_lead_with_gemini(
                        effective_api_key,
                        url,
                        clean_text,
                        selected_model,
                    )
                    row = {"source_url": url, "status": f"OK ({used_model})"}
                    row.update(lead.model_dump())
                    rows.append(row)
                except Exception as exc:
                    rows.append(
                        {
                            "source_url": url,
                            "status": f"ERROR: {exc}",
                            "company_name": "N/A",
                            "industry": "N/A",
                            "core_service_offered": "N/A",
                            "contact_email": "N/A",
                            "phone_number": "N/A",
                            "location": "N/A",
                            "one_line_pitch": "N/A",
                        }
                    )

            progress.empty()
            st.session_state["extracted_leads_df"] = pd.DataFrame(rows)

    if "extracted_leads_df" in st.session_state:
        leads_df: pd.DataFrame = st.session_state["extracted_leads_df"]
        st.subheader("Extracted Leads")
        st.dataframe(leads_df, use_container_width=True, hide_index=True)

        csv_bytes = leads_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Leads as CSV",
            data=csv_bytes,
            file_name="extracted_leads.csv",
            mime="text/csv",
            type="primary",
        )


if __name__ == "__main__":
    main()
