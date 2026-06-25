import pandas as pd
import numpy as np
import os

# Define paths
RESULTS_PATH = 'archive (1)/results.csv'
TOURNAMENTS_PATH = 'data-csv/tournaments.csv'
MATCHES_PATH = 'data-csv/matches.csv'

# 2026 World Cup Hosts
HOST_TEAMS = {"United States", "Canada", "Mexico"}

def calculate_expected_score(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))

def get_match_result(home_score, away_score):
    if home_score > away_score:
        return 2  # Win for team A
    elif home_score == away_score:
        return 1  # Draw
    else:
        return 0  # Loss for team A

def determine_tournament_importance(tournament_name):
    tournament_name = str(tournament_name).lower()
    if 'fifa world cup' in tournament_name and 'qualification' not in tournament_name:
        return 1.0
    elif any(x in tournament_name for x in ['continental', 'copa am', 'euro', 'african cup', 'asian cup', 'gold cup']):
        return 0.8
    elif 'qualification' in tournament_name:
        return 0.6
    else:
        return 0.4

def get_continent(team_name):
    """Map team to continent for same_continent feature."""
    europe = {
        "France", "Germany", "Spain", "England", "Italy", "Portugal", "Netherlands",
        "Belgium", "Croatia", "Switzerland", "Serbia", "Denmark", "Sweden", "Poland",
        "Ukraine", "Hungary", "Austria", "Norway", "Scotland", "Wales", "Greece",
        "Turkey", "Russia", "Czech Republic", "Slovakia", "Romania", "Albania",
        "Finland", "Iceland", "Northern Ireland", "Republic of Ireland", "Bosnia and Herzegovina",
        "Slovenia", "North Macedonia", "Kosovo", "Montenegro", "Faroe Islands", "Luxembourg",
        "Moldova", "Armenia", "Georgia", "Azerbaijan", "Belarus", "Estonia", "Latvia",
        "Lithuania", "Malta", "Cyprus", "San Marino", "Liechtenstein", "Andorra", "Gibraltar"
    }
    south_america = {
        "Brazil", "Argentina", "Colombia", "Uruguay", "Chile", "Ecuador", "Peru",
        "Paraguay", "Bolivia", "Venezuela", "Guyana", "Suriname"
    }
    north_america = {
        "United States", "Mexico", "Canada", "Costa Rica", "Panama", "Honduras",
        "El Salvador", "Guatemala", "Jamaica", "Trinidad and Tobago", "Haiti",
        "Cuba", "Curacao", "Bermuda", "Barbados"
    }
    africa = {
        "Morocco", "Senegal", "Nigeria", "Ghana", "Cameroon", "Egypt", "Algeria",
        "Tunisia", "Ivory Coast", "Mali", "South Africa", "Ethiopia", "Kenya",
        "Tanzania", "Zimbabwe", "Zambia", "Uganda", "DR Congo", "Angola",
        "Mozambique", "Burkina Faso", "Benin", "Cape Verde", "Guinea",
        "Guinea-Bissau", "Equatorial Guinea", "Gabon", "Congo", "Togo",
        "Liberia", "Sierra Leone", "Gambia", "Mauritania", "Niger",
        "Chad", "Central African Republic", "Rwanda", "Burundi",
        "Djibouti", "Eritrea", "Somalia", "South Sudan", "Sudan",
        "Libya", "Comoros", "Madagascar", "Seychelles", "Mauritius",
        "Reunion", "Malawi", "Namibia", "Botswana", "Lesotho",
        "Swaziland", "eSwatini"
    }
    asia = {
        "Japan", "South Korea", "Iran", "Saudi Arabia", "Australia", "China",
        "Qatar", "UAE", "Iraq", "Syria", "Uzbekistan", "Jordan", "Oman",
        "Bahrain", "Lebanon", "Kyrgyzstan", "Tajikistan", "Thailand",
        "Vietnam", "Indonesia", "Philippines", "Malaysia", "Singapore",
        "Myanmar", "Cambodia", "Laos", "Mongolia", "India", "Pakistan",
        "Bangladesh", "Sri Lanka", "Nepal", "Bhutan", "Maldives",
        "Afghanistan", "Turkmenistan", "Kazakhstan", "Yemen", "Kuwait",
        "North Korea", "Palestine", "Hong Kong", "Macau", "Chinese Taipei"
    }
    if team_name in europe: return "Europe"
    if team_name in south_america: return "South America"
    if team_name in north_america: return "North America"
    if team_name in africa: return "Africa"
    if team_name in asia: return "Asia/Oceania"
    return "Other"

def calculate_world_cup_experience(team_name, matches_df):
    """Number of World Cup matches a team has played historically."""
    home_matches = matches_df[matches_df['home_team_name'] == team_name]
    away_matches = matches_df[matches_df['away_team_name'] == team_name]
    return len(home_matches) + len(away_matches)

def process_data():
    print("Loading data...")
    df = pd.read_csv(RESULTS_PATH)
    try:
        matches_df = pd.read_csv(MATCHES_PATH)
    except:
        matches_df = pd.DataFrame(columns=['home_team_name', 'away_team_name'])

    # Preprocessing
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date', 'home_team', 'away_team', 'home_score', 'away_score'])
    df = df.drop_duplicates()

    # Keep all history for feature calculation (2000+), but only train on 2010+
    df = df[df['date'].dt.year >= 2000].copy()
    df = df.sort_values('date').reset_index(drop=True)

    # Initialize Elo & history dictionaries
    elo_ratings = {}
    elo_history = []
    team_history = {}

    features = []

    print("Processing matches to compute Elo and features...")
    for idx, row in df.iterrows():
        date = row['date']
        home = row['home_team']
        away = row['away_team']
        home_score = row['home_score']
        away_score = row['away_score']
        neutral = int(row['neutral'])
        tournament = row['tournament']

        # Initialize if not seen before
        for team in [home, away]:
            if team not in elo_ratings:
                elo_ratings[team] = 1500
                team_history[team] = {
                    'results': [],
                    'points': [],
                    'goals_scored': [],
                    'goals_conceded': [],
                    'goal_diffs': [],
                    'opponent_elos': [],
                    'last_date': None,
                    'unbeaten': 0,
                }

        elo_a_before = elo_ratings[home]
        elo_b_before = elo_ratings[away]

        # Elo update
        if home_score > away_score:
            actual_a, actual_b = 1, 0
        elif home_score == away_score:
            actual_a, actual_b = 0.5, 0.5
        else:
            actual_a, actual_b = 0, 1

        expected_a = calculate_expected_score(elo_a_before, elo_b_before)
        expected_b = calculate_expected_score(elo_b_before, elo_a_before)

        K = 30
        elo_a_after = elo_a_before + K * (actual_a - expected_a)
        elo_b_after = elo_b_before + K * (actual_b - expected_b)

        elo_history.append({'date': date, 'team': home, 'elo_before': elo_a_before, 'elo_after': elo_a_after})
        elo_history.append({'date': date, 'team': away, 'elo_before': elo_b_before, 'elo_after': elo_b_after})

        # -------- FEATURE CALCULATION (using data BEFORE this match) --------
        h = team_history[home]
        a = team_history[away]

        # --- Original features ---
        h_last_5_win = sum(h['results'][-5:]) / 5 if len(h['results']) >= 5 else (sum(h['results']) / len(h['results']) if h['results'] else 0.5)
        a_last_5_win = sum(a['results'][-5:]) / 5 if len(a['results']) >= 5 else (sum(a['results']) / len(a['results']) if a['results'] else 0.5)

        h_avg_goals_sc = np.mean(h['goals_scored']) if h['goals_scored'] else 1.0
        a_avg_goals_sc = np.mean(a['goals_scored']) if a['goals_scored'] else 1.0

        h_avg_goals_co = np.mean(h['goals_conceded']) if h['goals_conceded'] else 1.0
        a_avg_goals_co = np.mean(a['goals_conceded']) if a['goals_conceded'] else 1.0

        h_last_10_gd = np.sum(h['goal_diffs'][-10:]) if h['goal_diffs'] else 0
        a_last_10_gd = np.sum(a['goal_diffs'][-10:]) if a['goal_diffs'] else 0

        wc_exp_home = calculate_world_cup_experience(home, matches_df)
        wc_exp_away = calculate_world_cup_experience(away, matches_df)

        # --- NEW FEATURES ---

        # 1. Average Elo of opponents faced in last 10 matches
        h_avg_opp_elo = np.mean(h['opponent_elos'][-10:]) if h['opponent_elos'] else 1500
        a_avg_opp_elo = np.mean(a['opponent_elos'][-10:]) if a['opponent_elos'] else 1500

        # 2. Last 3 match points (W=3, D=1, L=0)
        h_last_3_pts = sum(h['points'][-3:]) if len(h['points']) >= 1 else 4.5  # 1.5 pts avg if no history
        a_last_3_pts = sum(a['points'][-3:]) if len(a['points']) >= 1 else 4.5

        # 3. Last 10 match points
        h_last_10_pts = sum(h['points'][-10:]) if len(h['points']) >= 1 else 15.0  # 1.5 avg * 10
        a_last_10_pts = sum(a['points'][-10:]) if len(a['points']) >= 1 else 15.0

        # 4. Unbeaten streak
        h_unbeaten = h['unbeaten']
        a_unbeaten = a['unbeaten']

        # 5. Host team bonus (2026 hosts: USA, Canada, Mexico)
        h_host = 1 if home in HOST_TEAMS else 0
        a_host = 1 if away in HOST_TEAMS else 0

        # 6. Same continent
        h_continent = get_continent(home)
        a_continent = get_continent(away)
        same_continent = 1 if h_continent == a_continent else 0

        # 7. Days since last match (fatigue/freshness)
        h_days_since = (date - h['last_date']).days if h['last_date'] is not None else 90
        a_days_since = (date - a['last_date']).days if a['last_date'] is not None else 90

        # 8 & 9. Goals scored / conceded last 5
        h_goals_sc_last5 = np.mean(h['goals_scored'][-5:]) if len(h['goals_scored']) >= 1 else 1.0
        a_goals_sc_last5 = np.mean(a['goals_scored'][-5:]) if len(a['goals_scored']) >= 1 else 1.0
        h_goals_co_last5 = np.mean(h['goals_conceded'][-5:]) if len(h['goals_conceded']) >= 1 else 1.0
        a_goals_co_last5 = np.mean(a['goals_conceded'][-5:]) if len(a['goals_conceded']) >= 1 else 1.0

        # Only store features for 2010+ matches to keep the training set meaningful
        if date.year >= 2010:
            feat_row = {
                'date': date,
                'team_A': home,
                'team_B': away,
                # Original features
                'elo_team_A': elo_a_before,
                'elo_team_B': elo_b_before,
                'elo_difference': elo_a_before - elo_b_before,
                'team_A_last_5_win_rate': h_last_5_win,
                'team_B_last_5_win_rate': a_last_5_win,
                'team_A_avg_goals_scored': h_avg_goals_sc,
                'team_B_avg_goals_scored': a_avg_goals_sc,
                'team_A_avg_goals_conceded': h_avg_goals_co,
                'team_B_avg_goals_conceded': a_avg_goals_co,
                'team_A_last_10_goal_difference': h_last_10_gd,
                'team_B_last_10_goal_difference': a_last_10_gd,
                'neutral_ground': neutral,
                'tournament_importance': determine_tournament_importance(tournament),
                'world_cup_experience_A': wc_exp_home,
                'world_cup_experience_B': wc_exp_away,
                # New features
                'avg_opp_elo_A': h_avg_opp_elo,
                'avg_opp_elo_B': a_avg_opp_elo,
                'last_3_pts_A': h_last_3_pts,
                'last_3_pts_B': a_last_3_pts,
                'last_10_pts_A': h_last_10_pts,
                'last_10_pts_B': a_last_10_pts,
                'unbeaten_streak_A': h_unbeaten,
                'unbeaten_streak_B': a_unbeaten,
                'host_A': h_host,
                'host_B': a_host,
                'same_continent': same_continent,
                'days_since_last_match_A': min(h_days_since, 365),
                'days_since_last_match_B': min(a_days_since, 365),
                'goals_scored_last5_A': h_goals_sc_last5,
                'goals_scored_last5_B': a_goals_sc_last5,
                'goals_conceded_last5_A': h_goals_co_last5,
                'goals_conceded_last5_B': a_goals_co_last5,
                'target': get_match_result(home_score, away_score)
            }
            features.append(feat_row)

        # -------- UPDATE team histories AFTER recording features --------
        elo_ratings[home] = elo_a_after
        elo_ratings[away] = elo_b_after

        # Home team updates
        h_result = 1 if actual_a == 1 else 0
        h_pts = 3 if actual_a == 1 else (1 if actual_a == 0.5 else 0)
        h['results'].append(h_result)
        h['points'].append(h_pts)
        h['goals_scored'].append(home_score)
        h['goals_conceded'].append(away_score)
        h['goal_diffs'].append(home_score - away_score)
        h['opponent_elos'].append(elo_b_before)
        h['last_date'] = date
        if actual_a >= 0.5:
            h['unbeaten'] += 1
        else:
            h['unbeaten'] = 0

        # Away team updates
        a_result = 1 if actual_b == 1 else 0
        a_pts = 3 if actual_b == 1 else (1 if actual_b == 0.5 else 0)
        a['results'].append(a_result)
        a['points'].append(a_pts)
        a['goals_scored'].append(away_score)
        a['goals_conceded'].append(home_score)
        a['goal_diffs'].append(away_score - home_score)
        a['opponent_elos'].append(elo_a_before)
        a['last_date'] = date
        if actual_b >= 0.5:
            a['unbeaten'] += 1
        else:
            a['unbeaten'] = 0

    print("Saving outputs...")
    elo_df = pd.DataFrame(elo_history)
    elo_df.to_csv('elo_history.csv', index=False)

    feat_df = pd.DataFrame(features)
    feat_df.to_csv('processed_features.csv', index=False)
    print(f"Data processing complete. Saved {len(feat_df)} rows with {len(feat_df.columns)} columns.")
    print("New features added:", ['avg_opp_elo_A', 'avg_opp_elo_B', 'last_3_pts_A', 'last_3_pts_B',
                                   'last_10_pts_A', 'last_10_pts_B', 'unbeaten_streak_A', 'unbeaten_streak_B',
                                   'host_A', 'host_B', 'same_continent', 'days_since_last_match_A',
                                   'days_since_last_match_B', 'goals_scored_last5_A', 'goals_scored_last5_B',
                                   'goals_conceded_last5_A', 'goals_conceded_last5_B'])

if __name__ == "__main__":
    process_data()
