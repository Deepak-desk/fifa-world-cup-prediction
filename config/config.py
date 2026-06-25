"""
config.py — Central configuration for FIFA WC 2026 Prediction Platform.

All constants, mappings, and hyperparameters live here.
Import this module in any file that needs shared constants.
"""

# ── Elo System ───────────────────────────────────────────────────────────────
DEFAULT_ELO: int = 1500
ELO_K_WORLD_CUP: int = 60       # FIFA World Cup (final + qualification)
ELO_K_CONTINENTAL: int = 40     # Copa América, Euros, AFCON, Asian Cup etc.
ELO_K_QUALIFICATION: int = 35   # All qualification campaigns
ELO_K_DEFAULT: int = 30         # Friendlies and other tournaments

# ── Data Splits ──────────────────────────────────────────────────────────────
HISTORY_START_YEAR: int = 2000   # Load from this year for feature warmup
TRAIN_START_YEAR: int = 2010     # Only train on matches from this year
TRAIN_END_YEAR: int = 2021       # Training set ends here (inclusive)
VAL_START_YEAR: int = 2022
VAL_END_YEAR: int = 2023         # Validation set
TEST_START_YEAR: int = 2024      # Test set: 2024 onwards

# ── Feature Engineering ───────────────────────────────────────────────────────
UNBEATEN_STREAK_CAP: int = 20    # Cap to prevent extreme outlier values
ROLLING_GOALS_WINDOW: int = 10   # Window for rolling goal averages
DAYS_SINCE_CAP: int = 365        # Cap days_since_last_match

# ── 2026 World Cup ────────────────────────────────────────────────────────────
HOST_TEAMS: set = {"United States", "Canada", "Mexico"}

QUALIFIED_TEAMS_48: list = [
    "Argentina", "France", "Brazil", "England", "Belgium", "Croatia",
    "Netherlands", "Italy", "Portugal", "Spain", "United States", "Switzerland",
    "Morocco", "Colombia", "Uruguay", "Germany", "Senegal", "Japan",
    "Mexico", "Denmark", "South Korea", "Australia", "Iran", "Serbia",
    "Ukraine", "Poland", "Wales", "Sweden", "Ecuador", "Peru",
    "Chile", "Austria", "Hungary", "Tunisia", "Algeria", "Egypt",
    "Saudi Arabia", "Nigeria", "Cameroon", "Canada", "Costa Rica", "Panama",
    "Ivory Coast", "Mali", "Turkey", "Norway", "Scotland", "Greece",
]

# ── Flag Emojis ───────────────────────────────────────────────────────────────
FLAG_MAP: dict = {
    "Argentina": "🇦🇷", "France": "🇫🇷", "Brazil": "🇧🇷",
    "England": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "Belgium": "🇧🇪", "Croatia": "🇭🇷",
    "Netherlands": "🇳🇱", "Italy": "🇮🇹", "Portugal": "🇵🇹",
    "Spain": "🇪🇸", "United States": "🇺🇸", "Switzerland": "🇨🇭",
    "Morocco": "🇲🇦", "Colombia": "🇨🇴", "Uruguay": "🇺🇾",
    "Germany": "🇩🇪", "Senegal": "🇸🇳", "Japan": "🇯🇵",
    "Mexico": "🇲🇽", "Denmark": "🇩🇰", "South Korea": "🇰🇷",
    "Australia": "🇦🇺", "Iran": "🇮🇷", "Serbia": "🇷🇸",
    "Ukraine": "🇺🇦", "Poland": "🇵🇱", "Wales": "🏴󠁧󠁢󠁷󠁬󠁳󠁿",
    "Sweden": "🇸🇪", "Ecuador": "🇪🇨", "Peru": "🇵🇪",
    "Chile": "🇨🇱", "Austria": "🇦🇹", "Hungary": "🇭🇺",
    "Tunisia": "🇹🇳", "Algeria": "🇩🇿", "Egypt": "🇪🇬",
    "Saudi Arabia": "🇸🇦", "Nigeria": "🇳🇬", "Cameroon": "🇨🇲",
    "Canada": "🇨🇦", "Costa Rica": "🇨🇷", "Panama": "🇵🇦",
    "Ivory Coast": "🇨🇮", "Mali": "🇲🇱", "Turkey": "🇹🇷",
    "Norway": "🇳🇴", "Scotland": "🏴󠁧󠁢󠁳󠁣󠁴󠁿", "Greece": "🇬🇷",
    "Paraguay": "🇵🇾", "Bolivia": "🇧🇴", "Venezuela": "🇻🇪",
    "Ghana": "🇬🇭", "South Africa": "🇿🇦", "Qatar": "🇶🇦",
    "UAE": "🇦🇪", "Iraq": "🇮🇶", "Honduras": "🇭🇳",
    "El Salvador": "🇸🇻", "Jamaica": "🇯🇲",
}

# ── World Cup Titles ──────────────────────────────────────────────────────────
WC_TITLES: dict = {
    "Brazil": 5, "Germany": 4, "Italy": 4, "Argentina": 3,
    "France": 2, "Uruguay": 2, "England": 1, "Spain": 1,
}

# ── Continent Mapping ─────────────────────────────────────────────────────────
EUROPE: set = {
    "France", "Germany", "Spain", "England", "Italy", "Portugal", "Netherlands",
    "Belgium", "Croatia", "Switzerland", "Serbia", "Denmark", "Sweden", "Poland",
    "Ukraine", "Hungary", "Austria", "Norway", "Scotland", "Wales", "Greece",
    "Turkey", "Russia", "Czech Republic", "Slovakia", "Romania", "Albania",
    "Finland", "Iceland", "Northern Ireland", "Republic of Ireland",
    "Bosnia and Herzegovina", "Slovenia", "North Macedonia", "Kosovo",
    "Montenegro", "Faroe Islands", "Luxembourg", "Moldova", "Armenia",
    "Georgia", "Azerbaijan", "Belarus", "Estonia", "Latvia", "Lithuania",
    "Malta", "Cyprus", "San Marino", "Liechtenstein", "Andorra", "Gibraltar",
}

SOUTH_AMERICA: set = {
    "Brazil", "Argentina", "Colombia", "Uruguay", "Chile", "Ecuador", "Peru",
    "Paraguay", "Bolivia", "Venezuela", "Guyana", "Suriname",
}

NORTH_AMERICA: set = {
    "United States", "Mexico", "Canada", "Costa Rica", "Panama", "Honduras",
    "El Salvador", "Guatemala", "Jamaica", "Trinidad and Tobago", "Haiti",
    "Cuba", "Curacao", "Bermuda", "Barbados",
}

AFRICA: set = {
    "Morocco", "Senegal", "Nigeria", "Ghana", "Cameroon", "Egypt", "Algeria",
    "Tunisia", "Ivory Coast", "Mali", "South Africa", "Ethiopia", "Kenya",
    "Tanzania", "Zimbabwe", "Zambia", "Uganda", "DR Congo", "Angola",
    "Mozambique", "Burkina Faso", "Benin", "Cape Verde", "Guinea",
    "Guinea-Bissau", "Equatorial Guinea", "Gabon", "Congo", "Togo",
    "Liberia", "Sierra Leone", "Gambia", "Mauritania", "Niger",
    "Chad", "Central African Republic", "Rwanda", "Burundi",
    "Djibouti", "Eritrea", "Somalia", "South Sudan", "Sudan",
    "Libya", "Comoros", "Madagascar", "Seychelles", "Mauritius",
    "Malawi", "Namibia", "Botswana", "Lesotho", "eSwatini",
}

ASIA_OCEANIA: set = {
    "Japan", "South Korea", "Iran", "Saudi Arabia", "Australia", "China",
    "Qatar", "UAE", "Iraq", "Syria", "Uzbekistan", "Jordan", "Oman",
    "Bahrain", "Lebanon", "Kyrgyzstan", "Tajikistan", "Thailand",
    "Vietnam", "Indonesia", "Philippines", "Malaysia", "Singapore",
    "Myanmar", "Cambodia", "Laos", "Mongolia", "India", "Pakistan",
    "Bangladesh", "Sri Lanka", "Nepal", "Bhutan", "Maldives",
    "Afghanistan", "Turkmenistan", "Kazakhstan", "Yemen", "Kuwait",
    "North Korea", "Palestine", "Hong Kong", "Macau", "Chinese Taipei",
    "New Zealand", "Fiji", "Papua New Guinea",
}


def get_continent(team_name: str) -> str:
    """Return the confederation/continent string for a given team name."""
    if team_name in EUROPE:
        return "Europe"
    if team_name in SOUTH_AMERICA:
        return "South America"
    if team_name in NORTH_AMERICA:
        return "North America"
    if team_name in AFRICA:
        return "Africa"
    if team_name in ASIA_OCEANIA:
        return "Asia/Oceania"
    return "Other"


# ── File Paths ────────────────────────────────────────────────────────────────
RESULTS_PATH: str = "data/results.csv"
TOURNAMENTS_PATH: str = "data/tournaments.csv"
MATCHES_PATH: str = "data/matches.csv"
ELO_HISTORY_PATH: str = "data/elo_history.csv"
FEATURES_PATH: str = "data/processed_features.csv"
BEST_MODEL_PATH: str = "models/best_model.pkl"
CALIBRATED_MODEL_PATH: str = "models/best_model_calibrated.pkl"
MODEL_FEATURES_PATH: str = "models/model_features.pkl"
MODEL_METRICS_PATH: str = "models/model_metrics.json"
CHAMPION_PROBS_PATH: str = "data/champion_probabilities.csv"
PREDICTION_ARCHIVE_PATH: str = "data/prediction_archive.csv"
