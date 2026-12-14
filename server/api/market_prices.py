
import os
import requests

RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"

BASE_URL = f"https://api.data.gov.in/resource/{RESOURCE_ID}"


def fetch_market_prices(
    commodity: str,
    state: str = "Maharashtra",
    district: str | None = None,
    limit: int = 20,
):
    api_key = os.getenv("DATA_GOV_IN_API_KEY")

    if not api_key:
        raise RuntimeError(
            "DATA_GOV_IN_API_KEY environment variable is missing."
        )

    params = {
        "api-key": api_key,
        "format": "json",
        "limit": min(max(limit, 1), 100),
        "offset": 0,
        "filters[State]": state,
        "filters[Commodity]": commodity,
    }

    if district:
        params["filters[District]"] = district

    response = requests.get(
    BASE_URL,
    params=params,
    timeout=20,
)

    print("Government API status:", response.status_code)
    print("Government API response:", response.text[:2000])

    response.raise_for_status()

    payload = response.json()
    records = payload.get("records", [])

    return {
        "commodity": commodity,
        "state": state,
        "district": district,
        "total": payload.get("total", len(records)),
        "records": records,
    }
