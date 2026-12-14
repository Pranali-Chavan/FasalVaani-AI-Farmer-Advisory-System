import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any
import requests

WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"

# Load .env variables if present
def _load_env_fallback():
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.is_file():
        try:
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("'\"")
                        if k and k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

_load_env_fallback()

# ============================================================
# CITY DICTIONARIES AND SUFFIXES (MARATHI & ENGLISH)
# ============================================================

DEV_CITY_MAP = {
    # Maharashtra Districts and Key Cities
    "पुणे": "Pune", "मुंबई": "Mumbai", "नागपूर": "Nagpur", "नाशिक": "Nashik",
    "सोलापूर": "Solapur", "कोल्हापूर": "Kolhapur", "सातारा": "Satara", "सांगली": "Sangli",
    "अहमदनगर": "Ahmednagar", "अहिल्यानगर": "Ahmednagar", "औरंगाबाद": "Aurangabad",
    "छत्रपती संभाजीनगर": "Chhatrapati Sambhajinagar", "संभाजीनगर": "Chhatrapati Sambhajinagar",
    "जळगाव": "Jalgaon", "नांदेड": "Nanded", "अमरावती": "Amravati", "अकोला": "Akola",
    "लातूर": "Latur", "धुळे": "Dhule", "परभणी": "Parbhani", "बीड": "Beed",
    "रत्नागिरी": "Ratnagiri", "सिंधुदुर्ग": "Sindhudurg", "रायगड": "Raigad", "ठाणे": "Thane",
    "पालघर": "Palghar", "धाराशिव": "Dharashiv", "उस्मानाबाद": "Osmanabad",
    "चंद्रपूर": "Chandrapur", "बुलढाणा": "Buldhana", "गोंदिया": "Gondia", "वर्धा": "Wardha",
    "यवतमाळ": "Yavatmal", "भंडारा": "Bhandara", "गडचिरोली": "Gadchiroli", "हिंगोली": "Hingoli",
    "वाशिम": "Washim", "जालना": "Jalna", "नंदुरबार": "Nandurbar", "कल्याण": "Kalyan",
    "डोंबिवली": "Dombivli", "नवी मुंबई": "Navi Mumbai", "पिंपरी": "Pimpri-Chinchwad",
    "चिंचवड": "Pimpri-Chinchwad", "बारामती": "Baramati", "पंढरपूर": "Pandharpur",
    "मालेगाव": "Malegaon", "इचलकरंजी": "Ichalkaranji", "कराड": "Karad",

    # Key Indian Cities
    "दिल्ली": "Delhi", "नवी दिल्ली": "New Delhi", "बंगळुरू": "Bengaluru",
    "बंगलोर": "Bengaluru", "चेन्नई": "Chennai", "कोलकाता": "Kolkata", "हैदराबाद": "Hyderabad",
    "जयपूर": "Jaipur", "भोपाळ": "Bhopal", "इंदूर": "Indore", "लखनौ": "Lucknow",
    "कानपूर": "Kanpur", "पाटणा": "Patna", "वाराणसी": "Varanasi", "अहमदाबाद": "Ahmedabad",
    "सुरत": "Surat", "बेळगाव": "Belagavi", "बेळगावी": "Belagavi", "धारवाड": "Dharwad",
    "बेल्लारी": "Bellary", "गोवा": "Goa",

    # International Cities
    "लंडन": "London", "पॅरिस": "Paris", "टोकियो": "Tokyo", "न्यूयॉर्क": "New York",
    "दुबई": "Dubai", "सिंगापूर": "Singapore",
}

SUFFIXES_DEV = ["चा", "ची", "चे", "च्या", "त", "ात", "तील", "मधील", "मध्ये", "हून", "वरून", "ला", "साठी", "चं"]
EXPANDED_DEV_MAP: dict[str, str] = {}
for base_name, eng_name in DEV_CITY_MAP.items():
    EXPANDED_DEV_MAP[base_name] = eng_name
    if base_name == "पुणे":
        for s in ["चा", "ची", "चे", "च्या", "त", "तील", "मधील", "मध्ये", "चं"]:
            EXPANDED_DEV_MAP["पुण्या" + s] = eng_name
    elif base_name == "सातारा":
        for s in ["चा", "ची", "चे", "च्या", "त", "तील", "मधील", "मध्ये", "चं"]:
            EXPANDED_DEV_MAP["साताऱ्या" + s] = eng_name
            EXPANDED_DEV_MAP["सातार्या" + s] = eng_name
    for s in SUFFIXES_DEV:
        EXPANDED_DEV_MAP[base_name + s] = eng_name

COMMON_ENG_INDIAN_CITIES = {
    "pune": "Pune", "mumbai": "Mumbai", "nagpur": "Nagpur", "nashik": "Nashik",
    "solapur": "Solapur", "kolhapur": "Kolhapur", "satara": "Satara", "sangli": "Sangli",
    "ahmednagar": "Ahmednagar", "ahilyanagar": "Ahmednagar", "aurangabad": "Aurangabad",
    "chhatrapati sambhajinagar": "Chhatrapati Sambhajinagar", "sambhajinagar": "Chhatrapati Sambhajinagar",
    "jalgaon": "Jalgaon", "nanded": "Nanded", "amravati": "Amravati", "akola": "Akola",
    "latur": "Latur", "dhule": "Dhule", "parbhani": "Parbhani", "beed": "Beed",
    "ratnagiri": "Ratnagiri", "sindhudurg": "Sindhudurg", "raigad": "Raigad", "thane": "Thane",
    "palghar": "Palghar", "dharashiv": "Dharashiv", "osmanabad": "Osmanabad",
    "chandrapur": "Chandrapur", "buldhana": "Buldhana", "gondia": "Gondia", "wardha": "Wardha",
    "yavatmal": "Yavatmal", "bhandara": "Bhandara", "gadchiroli": "Gadchiroli", "hingoli": "Hingoli",
    "washim": "Washim", "jalna": "Jalna", "nandurbar": "Nandurbar", "baramati": "Baramati",
    "pandharpur": "Pandharpur", "karad": "Karad", "ichalkaranji": "Ichalkaranji", "malegaon": "Malegaon",
    "delhi": "Delhi", "new delhi": "New Delhi", "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "chennai": "Chennai", "kolkata": "Kolkata", "hyderabad": "Hyderabad", "jaipur": "Jaipur",
    "ahmedabad": "Ahmedabad", "surat": "Surat", "bhopal": "Bhopal", "indore": "Indore",
    "lucknow": "Lucknow", "kanpur": "Kanpur", "patna": "Patna", "varanasi": "Varanasi",
    "belgaum": "Belagavi", "belagavi": "Belagavi", "dharwad": "Dharwad", "bellary": "Bellary",
    "london": "London", "paris": "Paris", "tokyo": "Tokyo", "new york": "New York",
    "dubai": "Dubai", "singapore": "Singapore", "sydney": "Sydney", "berlin": "Berlin",
}

EXPANDED_ENG_MAP: dict[str, str] = {}
SUFFIXES_ROMAN = ["che", "cha", "chi", "chya", "t", "at", "madhe", "madhye", "la", "sathi"]
for base_slug, proper_name in COMMON_ENG_INDIAN_CITIES.items():
    EXPANDED_ENG_MAP[base_slug] = proper_name
    for s in SUFFIXES_ROMAN:
        EXPANDED_ENG_MAP[base_slug + s] = proper_name
        EXPANDED_ENG_MAP[base_slug + " " + s] = proper_name
    if base_slug == "pune":
        for s in SUFFIXES_ROMAN:
            EXPANDED_ENG_MAP["punya" + s] = proper_name
    if base_slug == "satara":
        for s in SUFFIXES_ROMAN:
            EXPANDED_ENG_MAP["satarya" + s] = proper_name

WEATHER_KEYWORDS_DEV = ["हवामान", "तापमान", "पाऊस", "आर्द्रता", "थंडी", "ऊन"]
WEATHER_KEYWORDS_LATIN = [
    "weather", "temperature", "forecast", "climate", "rain", "raining", "rainy",
    "rainfall", "humidity", "temp", "havaman", "havamaan", "havaaman", "tapman",
    "tapmaan", "taapman", "taapmaan", "paus", "paaus", "barish", "mausam", "mosam"
]

AGRI_CLIMATE_PATTERNS = [
    r"(?:कोणते|काय|कसे)\s+हवामान\s+(?:योग्य|लागते|आवश्यक|पाहिजे|असावे)",
    r"हवामान\s+(?:कसे\s+असावे|कसे\s+लागते|कसे\s+पाहिजे|आवश्यकता)",
    r"(?:suitable|ideal|required|best|favorable|optimum)\s+(?:climate|weather|temperature)\s+for",
    r"(?:climate|weather|temperature)\s+(?:is\s+)?(?:best|suitable|ideal|required|needed|favorable|optimum)\s+for",
    r"(?:climate|weather|temperature)\s+(?:requirement|requirements|needed\s+for)",
]

# Time specification patterns
TIME_CURRENT_WORDS_ENG = {
    "current", "currently", "now", "right now", "today", "today's", "todays",
    "tonight", "live", "present", "at present", "latest", "at the moment",
    "this morning", "this evening", "this afternoon", "ongoing"
}

TIME_TOMORROW_WORDS_ENG = {
    "tomorrow", "tomorrow's", "tomorrows", "next day", "upcoming"
}

TIME_CURRENT_PATTERNS_DEV = [
    r"आज(?:चे|चा|ची|चं)?",
    r"सध्या(?:चे|चा|ची|चं)?",
    r"आता(?:चे|चा|ची|चं)?",
    r"थेट",
    r"चालू",
]

TIME_TOMORROW_PATTERNS_DEV = [
    r"उद्या(?:चे|चा|ची|चं)?",
]

TIME_CURRENT_ROMAN = {
    "aaj", "aajche", "aajcha", "aajchi", "aajch", "sadhya", "sadhyache",
    "aata", "aatache", "live"
}

TIME_TOMORROW_ROMAN = {
    "udya", "udyache", "udyacha", "udyachi"
}

STOP_WORDS = {
    "what", "which", "how", "when", "where", "who", "is", "the", "a", "an",
    "current", "live", "today", "now", "tomorrow", "tonight", "update", "status",
    "report", "forecast", "info", "information", "weather", "climate", "temp", "temperature",
    "tell", "me", "show", "give", "check", "please", "city"
}


def clean_city_string(s: str) -> str:
    s = re.sub(
        r"(?i)\b(today|tomorrow|tonight|now|currently|right now|please|update|status|report|live|forecast|info|information|weather|temperature|climate)\b",
        "",
        s,
    )
    s = re.sub(r"[\?\.\,\!\:\;\'\"]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def is_valid_city(name: str) -> bool:
    if not name or len(name) < 2:
        return False
    if name.lower() in STOP_WORDS:
        return False
    return True


def detect_weather_time(question: str) -> str | None:
    """
    Detects if the user specified a time indicator for weather:
    Returns:
        'tomorrow' -> User specifically asks for tomorrow's weather
        'current'  -> User specifically asks for current / today / live weather
        None       -> No time was specified (general weather question)
    """
    q = question.strip()
    q_lower = q.lower()

    # 1. Check tomorrow
    if any(re.search(pat, q) for pat in TIME_TOMORROW_PATTERNS_DEV):
        return "tomorrow"
    words = set(re.findall(r"[a-z']+", q_lower))
    if words.intersection(TIME_TOMORROW_WORDS_ENG) or words.intersection(TIME_TOMORROW_ROMAN):
        return "tomorrow"
    if "tomorrow" in q_lower or "next day" in q_lower:
        return "tomorrow"

    # 2. Check current / today / now
    if any(re.search(pat, q) for pat in TIME_CURRENT_PATTERNS_DEV):
        return "current"
    if words.intersection(TIME_CURRENT_WORDS_ENG) or words.intersection(TIME_CURRENT_ROMAN):
        return "current"
    if any(p in q_lower for p in ["right now", "at present", "this morning", "this evening", "at the moment"]):
        return "current"

    return None


# ============================================================
# WEATHER QUERY DETECTION & CITY EXTRACTION
# ============================================================

def is_weather_query(question: str) -> tuple[bool, str | None, str | None]:
    """
    Determines if the user's question is inquiring about weather/climate.

    Returns:
        (is_weather, city_name_or_None, time_target_or_None)
        - is_weather: bool
        - city: extracted city or None
        - time_target: 'current', 'tomorrow', or None (if no time specified)
    """
    q = question.strip()
    q_lower = q.lower()

    # 1. Exclusion for agronomic crop requirements (e.g. ideal climate for growing sugarcane)
    for pat in AGRI_CLIMATE_PATTERNS:
        if re.search(pat, q_lower):
            return False, None, None

    # 2. Check if any weather intent keyword exists
    has_weather_dev = any(k in q for k in WEATHER_KEYWORDS_DEV)
    words_latin = set(re.findall(r"[a-z]+", q_lower))
    has_weather_latin = any(k in words_latin or k in q_lower for k in WEATHER_KEYWORDS_LATIN)

    if not (has_weather_dev or has_weather_latin):
        return False, None, None

    time_target = detect_weather_time(question)

    # 3. City extraction
    # A) Check Devanagari dictionary (exact and inflected forms)
    for dev_k in sorted(EXPANDED_DEV_MAP.keys(), key=len, reverse=True):
        if dev_k in q:
            return True, EXPANDED_DEV_MAP[dev_k], time_target

    # B) Check English / Romanized dictionary
    for eng_k in sorted(EXPANDED_ENG_MAP.keys(), key=len, reverse=True):
        pattern = r"\b" + re.escape(eng_k) + r"\b"
        if re.search(pattern, q_lower):
            return True, EXPANDED_ENG_MAP[eng_k], time_target

    # C) Regex extraction for international or unlisted cities
    # Pattern: weather in/of/for <City>
    m = re.search(
        r"(?:weather|temperature|forecast|climate|rain|raining|rainfall|humidity|temp)\s+(?:in|of|at|for|around)\s+([A-Za-z\s]+)",
        q,
        re.I,
    )
    if m:
        c = clean_city_string(m.group(1))
        if is_valid_city(c):
            return True, c, time_target

    # Pattern: how is the weather in <City> / is it raining in <City>
    m = re.search(
        r"(?:how(?:[\'\’]?s| is) the weather in|is it raining in)\s+([A-Za-z\s]+)",
        q,
        re.I,
    )
    if m:
        c = clean_city_string(m.group(1))
        if is_valid_city(c):
            return True, c, time_target

    # Pattern: <City> weather / <City>'s temperature
    m = re.search(
        r"([A-Za-z\s]+?)(?:[\'\’]s)?\s+(?:weather|temperature|forecast|climate|temp)\b",
        q,
        re.I,
    )
    if m:
        c = clean_city_string(m.group(1))
        c = re.sub(
            r"(?i)\b(what is the|what is|how is the|how is|check|tell me the|tell me|show me|current)\b",
            "",
            c,
        ).strip()
        if is_valid_city(c):
            return True, c, time_target

    # Weather keyword present, but no city specified
    return True, None, time_target


# ============================================================
# OPENWEATHER API CALL (CURRENT WEATHER)
# ============================================================

def fetch_weather(city: str, country_code: str | None = None) -> dict[str, Any]:
    """
    Fetch current live weather from OpenWeather API for any city.
    Automatically handles Indian cities and international cities.
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENWEATHER_API_KEY environment variable is missing."
        )

    city_clean = city.strip().strip("'\"")

    attempts = []
    if country_code:
        attempts.append({"q": f"{city_clean},{country_code}", "appid": api_key, "units": "metric"})
        attempts.append({"q": city_clean, "appid": api_key, "units": "metric"})
    else:
        attempts.append({"q": city_clean, "appid": api_key, "units": "metric"})
        attempts.append({"q": f"{city_clean},IN", "appid": api_key, "units": "metric"})

    response = None
    last_error = None

    for params in attempts:
        try:
            resp = requests.get(WEATHER_URL, params=params, timeout=15)
            if resp.status_code == 200:
                response = resp
                break
            elif resp.status_code == 401:
                raise RuntimeError("OpenWeather API key is invalid or not activated yet.")
            elif resp.status_code == 404:
                last_error = ValueError(f"City not found: {city_clean}")
                continue
            else:
                resp.raise_for_status()
        except requests.RequestException as exc:
            last_error = exc

    if response is None:
        if isinstance(last_error, Exception):
            raise last_error
        raise ValueError(f"City not found: {city_clean}")

    data = response.json()

    weather = data.get("weather", [{}])[0]
    main = data.get("main", {})
    wind = data.get("wind", {})

    return {
        "city": data.get("name", city_clean),
        "country": data.get("sys", {}).get("country", country_code or "IN"),
        "temperature_c": main.get("temp"),
        "feels_like_c": main.get("feels_like"),
        "humidity_percent": main.get("humidity"),
        "condition": weather.get("main", "Unknown"),
        "description": weather.get("description", "Unavailable"),
        "wind_speed_mps": wind.get("speed"),
        "cloudiness_percent": data.get("clouds", {}).get("all"),
        "observed_at_unix": data.get("dt"),
    }


# ============================================================
# OPENWEATHER API CALL (TOMORROW'S FORECAST)
# ============================================================

def fetch_weather_forecast(city: str, country_code: str | None = None) -> dict[str, Any]:
    """
    Fetch tomorrow's weather forecast from OpenWeather 5-day/3-hour Forecast API.
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENWEATHER_API_KEY environment variable is missing.")

    city_clean = city.strip().strip("'\"")

    attempts = []
    if country_code:
        attempts.append({"q": f"{city_clean},{country_code}", "appid": api_key, "units": "metric"})
        attempts.append({"q": city_clean, "appid": api_key, "units": "metric"})
    else:
        attempts.append({"q": city_clean, "appid": api_key, "units": "metric"})
        attempts.append({"q": f"{city_clean},IN", "appid": api_key, "units": "metric"})

    response = None
    last_error = None

    for params in attempts:
        try:
            resp = requests.get(FORECAST_URL, params=params, timeout=15)
            if resp.status_code == 200:
                response = resp
                break
            elif resp.status_code == 401:
                raise RuntimeError("OpenWeather API key is invalid or not activated yet.")
            elif resp.status_code == 404:
                last_error = ValueError(f"City not found: {city_clean}")
                continue
            else:
                resp.raise_for_status()
        except requests.RequestException as exc:
            last_error = exc

    if response is None:
        if isinstance(last_error, Exception):
            raise last_error
        raise ValueError(f"City not found: {city_clean}")

    data = response.json()
    tz_offset = data.get("city", {}).get("timezone", 0)
    city_now = datetime.now(timezone.utc) + timedelta(seconds=tz_offset)
    tomorrow_date = (city_now + timedelta(days=1)).strftime("%Y-%m-%d")

    blocks = []
    for item in data.get("list", []):
        dt_txt = item.get("dt_txt", "")
        item_utc = datetime.strptime(dt_txt, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        item_local = item_utc + timedelta(seconds=tz_offset)
        if item_local.strftime("%Y-%m-%d") == tomorrow_date:
            blocks.append(item)

    if not blocks:
        blocks = data.get("list", [])[1:9]

    temps = [b.get("main", {}).get("temp") for b in blocks if b.get("main", {}).get("temp") is not None]
    min_temp = round(min(temps), 1) if temps else None
    max_temp = round(max(temps), 1) if temps else None
    avg_temp = round(sum(temps) / len(temps), 1) if temps else None

    descriptions = [b.get("weather", [{}])[0].get("description", "") for b in blocks]
    rain_items = [d for d in descriptions if "rain" in d.lower()]
    description = rain_items[0] if rain_items else (
        max(set(descriptions), key=descriptions.count) if descriptions else "Fair"
    )

    humidities = [b.get("main", {}).get("humidity", 0) for b in blocks]
    avg_humidity = round(sum(humidities) / len(humidities)) if humidities else 0

    winds = [b.get("wind", {}).get("speed", 0) for b in blocks]
    max_wind = round(max(winds), 1) if winds else 0

    return {
        "city": data.get("city", {}).get("name", city_clean),
        "country": data.get("city", {}).get("country", country_code or "IN"),
        "forecast_date": tomorrow_date,
        "temp_min_c": min_temp,
        "temp_max_c": max_temp,
        "temp_c": avg_temp,
        "description": description,
        "humidity_percent": avg_humidity,
        "wind_speed_mps": max_wind,
    }


# ============================================================
# WEATHER MESSAGE FORMATTING
# ============================================================

WEATHER_DESCRIPTIONS_MARATHI = {
    "clear sky": "निरभ्र आकाश",
    "few clouds": "काही प्रमाणात ढगाळ",
    "scattered clouds": "विखुरलेले ढग",
    "broken clouds": "मध्यम ढगाळ वातावरण",
    "overcast clouds": "पूर्णपणे ढगाळ वातावरण",
    "light rain": "हलका पाऊस",
    "moderate rain": "मध्यम पाऊस",
    "heavy intensity rain": "मुसळधार पाऊस",
    "very heavy rain": "अति मुसळधार पाऊस",
    "extreme rain": "अतिवृष्टी",
    "freezing rain": "गोठवणारा पाऊस",
    "light intensity shower rain": "पावसाची हलकी सर",
    "shower rain": "पावसाची सर",
    "heavy intensity shower rain": "पावसाची जोरदार सर",
    "ragged shower rain": "खंडित जोरदार पाऊस",
    "light thunderstorm": "हलकी मेघगर्जना व पाऊस",
    "thunderstorm": "मेघगर्जनेसह वादळी पाऊस",
    "heavy thunderstorm": "तीव्र वादळी पाऊस",
    "thunderstorm with light rain": "मेघगर्जनेसह हलका पाऊस",
    "thunderstorm with rain": "मेघगर्जनेसह पाऊस",
    "thunderstorm with heavy rain": "मेघगर्जनेसह मुसळधार पाऊस",
    "light snow": "हलकी हिमवृष्टी",
    "snow": "हिमवृष्टी",
    "heavy snow": "मुसळधार बर्फवृष्टी",
    "mist": "हलके धुके",
    "fog": "दाट धुके",
    "haze": "धुरकट वातावरण",
    "smoke": "धूरकट वातावरण",
    "dust": "धुळीचे वातावरण",
    "sand": "वाळूचे वादळ",
}

WEATHER_CONDITIONS_MARATHI = {
    "clear": "निरभ्र आकाश (Clear sky)",
    "clouds": "ढगाळ वातावरण (Cloudy)",
    "rain": "पाऊस (Rain)",
    "drizzle": "रिमझिम पाऊस (Drizzle)",
    "thunderstorm": "वादळी पाऊस (Thunderstorm)",
    "snow": "हिमवृष्टी (Snow)",
    "mist": "धुके (Mist)",
    "fog": "दाट धुके (Fog)",
    "haze": "धुरकट वातावरण (Haze)",
    "smoke": "धूर (Smoke)",
    "dust": "धुळीचे वातावरण (Dust)",
    "sand": "वाळूचे वादळ (Sand)",
    "squall": "वादळी वारे (Squall)",
    "tornado": "चक्रीवादळ (Tornado)",
}


def format_weather_message(data: dict, in_marathi: bool = False) -> str:
    """Format current live OpenWeather data into a clean, professional response."""
    desc_key = data.get("description", "").lower()
    cond_key = data.get("condition", "").lower()

    if in_marathi:
        desc_mr = WEATHER_DESCRIPTIONS_MARATHI.get(
            desc_key,
            WEATHER_CONDITIONS_MARATHI.get(
                cond_key, data.get("description", "").capitalize()
            ),
        )
        return (
            f"🌤️ {data['city']}, {data['country']} येथील सद्य हवामान स्थिती:\n\n"
            f"• वातावरण: {desc_mr}\n"
            f"• तापमान: {data['temperature_c']}°C\n"
            f"• जाणवणारे तापमान (Feels like): {data['feels_like_c']}°C\n"
            f"• आर्द्रता (Humidity): {data['humidity_percent']}%\n"
            f"• वाऱ्याचा वेग (Wind speed): {data['wind_speed_mps']} मी/सेकंद\n"
            f"• ढगांचे प्रमाण (Cloud cover): {data['cloudiness_percent']}%\n\n"
            "माहिती स्रोत: OpenWeather थेट हवामान सेवा."
        )
    else:
        return (
            f"🌤️ Current weather in {data['city']}, {data['country']}\n\n"
            f"• Condition: {data['description'].capitalize()}\n"
            f"• Temperature: {data['temperature_c']}°C\n"
            f"• Feels like: {data['feels_like_c']}°C\n"
            f"• Humidity: {data['humidity_percent']}%\n"
            f"• Wind speed: {data['wind_speed_mps']} m/s\n"
            f"• Cloud cover: {data['cloudiness_percent']}%\n\n"
            "Source: OpenWeather live weather data."
        )


def format_forecast_message(data: dict, in_marathi: bool = False) -> str:
    """Format tomorrow's OpenWeather forecast into a clean, professional response."""
    desc_key = data.get("description", "").lower()

    if in_marathi:
        desc_mr = WEATHER_DESCRIPTIONS_MARATHI.get(
            desc_key, data.get("description", "").capitalize()
        )
        return (
            f"🌤️ {data['city']}, {data['country']} येथील उद्याचा ({data.get('forecast_date', 'उद्या')}) हवामान अंदाज:\n\n"
            f"• अपेक्षित वातावरण: {desc_mr}\n"
            f"• अपेक्षित तापमान: {data.get('temp_c')}°C (किमान: {data.get('temp_min_c')}°C, कमाल: {data.get('temp_max_c')}°C)\n"
            f"• सरासरी आर्द्रता (Humidity): {data.get('humidity_percent')}%\n"
            f"• वाऱ्याचा कमाल वेग: {data.get('wind_speed_mps')} मी/सेकंद\n\n"
            "माहिती स्रोत: OpenWeather हवामान अंदाज सेवा."
        )
    else:
        return (
            f"🌤️ Weather forecast for {data['city']}, {data['country']} tomorrow ({data.get('forecast_date', 'Tomorrow')}):\n\n"
            f"• Expected condition: {data.get('description', '').capitalize()}\n"
            f"• Expected temperature: {data.get('temp_c')}°C (Min: {data.get('temp_min_c')}°C, Max: {data.get('temp_max_c')}°C)\n"
            f"• Average humidity: {data.get('humidity_percent')}%\n"
            f"• Maximum wind speed: up to {data.get('wind_speed_mps')} m/s\n\n"
            "Source: OpenWeather forecast data."
        )
