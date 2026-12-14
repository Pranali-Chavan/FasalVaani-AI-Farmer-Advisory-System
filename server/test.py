
import os
import requests

API_KEY = os.getenv("DATA_GOV_IN_API_KEY")

RESOURCE_ID = "59585768-0d79-4b64-9de6-6f13388a1d24"

url = f"https://api.data.gov.in/resource/{RESOURCE_ID}"

if not API_KEY:
    raise RuntimeError(
        "Set DATA_GOV_IN_API_KEY in PowerShell first."
    )

params = {
    "api-key": API_KEY,
    "format": "json",
    "offset": 0,
    "limit": 1,
}

try:
    print("Testing Data.gov.in API...")

    response = requests.get(
        url,
        params=params,
        timeout=(10, 60),
    )

    print("HTTP status:", response.status_code)
    response.raise_for_status()

    data = response.json()
    print("Response received successfully.")
    print("Total records:", data.get("total"))
    print("First record:", data.get("records", [])[:1])

except requests.exceptions.ConnectTimeout:
    print("Connection timed out. The server did not connect in time.")

except requests.exceptions.ReadTimeout:
    print("Read timed out. The server did not respond within 60 seconds.")

except requests.exceptions.HTTPError as error:
    print("HTTP error:", error.response.status_code)
    print("Response:", error.response.text[:1000])

except requests.exceptions.RequestException as error:
    print("Network/request error:", error)
