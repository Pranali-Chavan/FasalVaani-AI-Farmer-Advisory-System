
import os
import logging
from urllib import response
import requests

from dotenv import load_dotenv
from pathlib import Path

logger = logging.getLogger(__name__)

# Load environment variables from backend .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

MANDI_API_URL = "https://mandibhavaajka.com/api/v1/prices/latest"
MANDI_API_KEY = os.getenv("MANDIBHAV_API_KEY")


def get_mandi_prices(
    commodity: str,
    state: str = "maharashtra",
    district: str | None = None,
    mandi: str | None = None,
    limit: int = 20,
):
    """Fetch the latest available mandi prices for a commodity."""

    if not MANDI_API_KEY:
        raise RuntimeError(
            "MANDIBHAV_API_KEY is not configured in .env"
        )

    if not commodity or not commodity.strip():
        raise ValueError("Commodity cannot be empty.")

    params = {
        "commodity": commodity.strip(),
        "state": state.strip(),
        "limit": max(1, min(limit, 100)),
    }

    if district:
        params["district"] = district.strip()

    if mandi:
        params["mandi"] = mandi.strip()

    headers = {
        "Authorization": f"Bearer {MANDI_API_KEY}",
        "Accept": "application/json",
    }

    try:
        response = requests.get(
            MANDI_API_URL,
            headers=headers,
            params=params,
            timeout=20,
        )

        print("MANDI STATUS:", response.status_code)
        print("MANDI RESPONSE:", response.text[:3000])

        response.raise_for_status()

        try:
            result = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "The mandi API returned invalid JSON."
            ) from exc

    except requests.Timeout as exc:
        raise RuntimeError(
            "The mandi price service timed out."
        ) from exc

    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None

        if status == 401:
            message = "Mandi API authentication failed. Check your API key."
        elif status == 429:
            message = "Mandi API rate limit reached. Try again later."
        else:
            message = f"Mandi API request failed (HTTP {status or 'unknown'})."

        raise RuntimeError(message) from exc

    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not connect to the mandi price service."
        ) from exc

    if not isinstance(result, dict):
        raise RuntimeError("Unexpected response format from the mandi API.")

    if result.get("error"):
        error = result["error"]

        if isinstance(error, dict):
            message = error.get("message", "The mandi API returned an error.")
        else:
            message = str(error)

        raise RuntimeError(message)

    data = result.get("data")

    if not isinstance(data, list):
        raise RuntimeError(
            "The mandi API response does not contain a valid data list."
        )

    # Empty data is a valid response, not an exception.
    logger.info(
        "Mandi API returned %d records for %s.",
        len(data),
        commodity,
    )

    return data
