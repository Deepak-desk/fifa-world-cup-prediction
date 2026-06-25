import pandas as pd
import numpy as np
import pickle
from collections import defaultdict
from tqdm import tqdm

QUALIFIED_TEAMS_48 = [
    "Argentina", "France", "Brazil", "England", "Belgium", "Croatia", "Netherlands", "Italy",
    "Portugal", "Spain", "United States", "Switzerland", "Morocco", "Colombia", "Uruguay", "Germany",
    "Senegal", "Japan", "Mexico", "Denmark", "South Korea", "Australia", "Iran", "Serbia",
    "Ukraine", "Poland", "Wales", "Sweden", "Ecuador", "Peru", "Chile", "Austria",
    "Hungary", "Tunisia", "Algeria", "Egypt", "Saudi Arabia", "Nigeria", "Cameroon", "Canada",
    "Costa Rica", "Panama", "Ivory Coast", "Mali", "Turkey", "Norway", "Scotland", "Greece"
]

HOST_TEAMS = {"United States", "Canada", "Mexico"}

def _get_continent(team_name):
    europe = {"France","Germany","Spain","England","Italy","Portugal","Netherlands","Belgium",
              "Croatia","Switzerland","Serbia","Denmark","Sweden","Poland","Ukraine","Hungary",
              "Austria","Norway","Scotland","Wales","Greece","Turkey","Albania","Finland"}
    south_america = {"Brazil","Argentina","Colombia","Uruguay","Chile","Ecuador","Peru","Paraguay","Bolivia","Venezuela"}
    north_america = {"United States","Mexico","Canada","Costa Rica","Panama","Honduras","El Salvador","Guatemala","Jamaica"}
    africa = {"Morocco","Senegal","Nigeria","Ghana","Cameroon","Egypt","Algeria","Tunisia","Ivory Coast","Mali"}
    if team_name in europe: return "Europe"
    if team_name in south_america: return "South America"
    if team_name in north_america: return "North America"
    if team_name in africa: return "Africa"
    return "Asia/Oceania"


def load_latest_stats():
    """Load the most recent feature values for each qualified team."""
    try:
        df = pd.read_csv('processed_features.csv')
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date', ascending=False)

        latest_stats = {}
        for team in QUALIFIED_TEAMS_48:
            team_data = df[(df['team_A'] == team) | (df['team_B'] == team)]
            if not team_data.empty:
                last_match = team_data.iloc[0]
                is_A = last_match['team_A'] == team

                def get(col_a, col_b, default=0):
                    col = col_a if is_A else col_b
                    return last_match[col] if col in last_match.index else default

                latest_stats[team] = {
                    'elo':            get('elo_team_A', 'elo_team_B', 1500),
                    'win_rate':       get('team_A_last_5_win_rate', 'team_B_last_5_win_rate', 0.5),
                    'avg_scored':     get('team_A_avg_goals_scored', 'team_B_avg_goals_scored', 1.0),
                    'avg_conceded':   get('team_A_avg_goals_conceded', 'team_B_avg_goals_conceded', 1.0),
                    'gd':             get('team_A_last_10_goal_difference', 'team_B_last_10_goal_difference', 0),
                    'wc_exp':         get('world_cup_experience_A', 'world_cup_experience_B', 0),
                    'avg_opp_elo':    get('avg_opp_elo_A', 'avg_opp_elo_B', 1500),
                    'last_3_pts':     get('last_3_pts_A', 'last_3_pts_B', 4.5),
                    'last_10_pts':    get('last_10_pts_A', 'last_10_pts_B', 15.0),
                    'unbeaten':       get('unbeaten_streak_A', 'unbeaten_streak_B', 0),
                    'days_since':     get('days_since_last_match_A', 'days_since_last_match_B', 30),
                    'goals_sc_last5': get('goals_scored_last5_A', 'goals_scored_last5_B', 1.0),
                    'goals_co_last5': get('goals_conceded_last5_A', 'goals_conceded_last5_B', 1.0),
                }
            else:
                latest_stats[team] = {
                    'elo': 1500, 'win_rate': 0.5, 'avg_scored': 1.0, 'avg_conceded': 1.0,
                    'gd': 0, 'wc_exp': 0, 'avg_opp_elo': 1500, 'last_3_pts': 4.5,
                    'last_10_pts': 15.0, 'unbeaten': 0, 'days_since': 30,
                    'goals_sc_last5': 1.0, 'goals_co_last5': 1.0,
                }
        return latest_stats
    except Exception as e:
        print("Could not load full stats, using defaults. Error:", e)
        return {team: {
            'elo': 1500, 'win_rate': 0.5, 'avg_scored': 1.0, 'avg_conceded': 1.0,
            'gd': 0, 'wc_exp': 0, 'avg_opp_elo': 1500, 'last_3_pts': 4.5,
            'last_10_pts': 15.0, 'unbeaten': 0, 'days_since': 30,
            'goals_sc_last5': 1.0, 'goals_co_last5': 1.0,
        } for team in QUALIFIED_TEAMS_48}


def _build_feature_row(team_a, team_b, stat_a, stat_b):
    return {
        'elo_team_A':                    stat_a['elo'],
        'elo_team_B':                    stat_b['elo'],
        'elo_difference':                stat_a['elo'] - stat_b['elo'],
        'team_A_last_5_win_rate':        stat_a['win_rate'],
        'team_B_last_5_win_rate':        stat_b['win_rate'],
        'team_A_avg_goals_scored':       stat_a['avg_scored'],
        'team_B_avg_goals_scored':       stat_b['avg_scored'],
        'team_A_avg_goals_conceded':     stat_a['avg_conceded'],
        'team_B_avg_goals_conceded':     stat_b['avg_conceded'],
        'team_A_last_10_goal_difference': stat_a['gd'],
        'team_B_last_10_goal_difference': stat_b['gd'],
        'neutral_ground':                1,
        'tournament_importance':         1.0,
        'world_cup_experience_A':        stat_a['wc_exp'],
        'world_cup_experience_B':        stat_b['wc_exp'],
        'avg_opp_elo_A':                 stat_a['avg_opp_elo'],
        'avg_opp_elo_B':                 stat_b['avg_opp_elo'],
        'last_3_pts_A':                  stat_a['last_3_pts'],
        'last_3_pts_B':                  stat_b['last_3_pts'],
        'last_10_pts_A':                 stat_a['last_10_pts'],
        'last_10_pts_B':                 stat_b['last_10_pts'],
        'unbeaten_streak_A':             stat_a['unbeaten'],
        'unbeaten_streak_B':             stat_b['unbeaten'],
        'host_A':                        1 if team_a in HOST_TEAMS else 0,
        'host_B':                        1 if team_b in HOST_TEAMS else 0,
        'same_continent':                1 if _get_continent(team_a) == _get_continent(team_b) else 0,
        'days_since_last_match_A':       stat_a['days_since'],
        'days_since_last_match_B':       stat_b['days_since'],
        'goals_scored_last5_A':          stat_a['goals_sc_last5'],
        'goals_scored_last5_B':          stat_b['goals_sc_last5'],
        'goals_conceded_last5_A':        stat_a['goals_co_last5'],
        'goals_conceded_last5_B':        stat_b['goals_co_last5'],
    }


def predict_match(team_a, team_b, model, features_list, stats):
    """Single-match prediction. Returns [p_loss, p_draw, p_win] for team_a."""
    stat_a = stats.get(team_a, {})
    stat_b = stats.get(team_b, {})
    feature_dict = _build_feature_row(team_a, team_b, stat_a, stat_b)
    X = pd.DataFrame([feature_dict])
    X_model = X[[f for f in features_list if f in X.columns]].fillna(0)
    probs = model.predict_proba(X_model)[0]
    classes = list(model.classes_)
    p = {c: pr for c, pr in zip(classes, probs)}
    return [p.get(0, 0.33), p.get(1, 0.34), p.get(2, 0.33)]


def _precompute_prob_table(teams, model, features_list, stats):
    """
    Precompute all pairwise match probabilities (vectorized batch call).
    Returns: dict[(team_a, team_b)] -> np.array([p_loss, p_draw, p_win])
    """
    rows = []
    pairs = []
    for i, ta in enumerate(teams):
        for j, tb in enumerate(teams):
            if i != j:
                rows.append(_build_feature_row(ta, tb, stats[ta], stats[tb]))
                pairs.append((ta, tb))

    X_batch = pd.DataFrame(rows)[[f for f in features_list if f in pd.DataFrame(rows).columns]].fillna(0)
    all_probs = model.predict_proba(X_batch)
    classes = list(model.classes_)

    prob_table = {}
    for (ta, tb), prob_row in zip(pairs, all_probs):
        p = {c: pr for c, pr in zip(classes, prob_row)}
        prob_table[(ta, tb)] = np.array([p.get(0, 0.33), p.get(1, 0.34), p.get(2, 0.33)], dtype=float)
    return prob_table


def simulate_group_stage(groups, prob_table):
    """Simulate a group stage using pre-computed probability table."""
    group_standings = {}
    for group_name, teams in groups.items():
        points = {t: 0 for t in teams}
        gd     = {t: 0 for t in teams}

        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                ta, tb = teams[i], teams[j]
                probs = prob_table[(ta, tb)].copy()
                probs /= probs.sum()
                outcome = np.random.choice(3, p=probs)

                if outcome == 2:
                    points[ta] += 3; gd[ta] += 1; gd[tb] -= 1
                elif outcome == 1:
                    points[ta] += 1; points[tb] += 1
                else:
                    points[tb] += 3; gd[tb] += 1; gd[ta] -= 1

        sorted_teams = sorted(teams, key=lambda x: (points[x], gd[x]), reverse=True)
        group_standings[group_name] = sorted_teams
    return group_standings


def simulate_knockout(teams, prob_table):
    """Simulate knockout rounds using pre-computed probability table."""
    current_round = teams[:]
    while len(current_round) > 1:
        next_round = []
        for i in range(0, len(current_round), 2):
            ta, tb = current_round[i], current_round[i + 1]

            if (ta, tb) in prob_table:
                probs = prob_table[(ta, tb)]
            else:
                # If not precomputed (teams might have been added mid-simulation), use 50/50
                probs = np.array([0.33, 0.34, 0.33])

            prob_a = max(0.0, float(probs[2]) + float(probs[1]) * 0.5)
            prob_b = max(0.0, float(probs[0]) + float(probs[1]) * 0.5)
            total  = prob_a + prob_b
            if total <= 0:
                prob_a, prob_b = 0.5, 0.5
            else:
                prob_a, prob_b = prob_a / total, prob_b / total

            winner = ta if np.random.random() < prob_a else tb
            next_round.append(winner)
        current_round = next_round
    return current_round[0]


def run_simulation(n_simulations=10000):
    try:
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('model_features.pkl', 'rb') as f:
            features_list = pickle.load(f)
    except FileNotFoundError:
        print("Model not found. Please run model_training.py first.")
        return

    stats = load_latest_stats()

    # Sort by Elo for realistic seeding
    sorted_by_elo = sorted(QUALIFIED_TEAMS_48, key=lambda x: stats[x]['elo'], reverse=True)

    # 12 Groups of 4
    groups = {f'Group {chr(65+i)}': [] for i in range(12)}
    for i in range(12):
        groups[f'Group {chr(65+i)}'].extend([
            sorted_by_elo[i],
            sorted_by_elo[12 + i],
            sorted_by_elo[24 + i],
            sorted_by_elo[36 + i],
        ])

    print("Pre-computing all pairwise match probabilities (vectorized)...")
    prob_table = _precompute_prob_table(QUALIFIED_TEAMS_48, model, features_list, stats)
    print(f"Done. {len(prob_table)} match pairs cached.")

    champions = defaultdict(int)
    elo_proxy = {t: stats[t]['elo'] for t in QUALIFIED_TEAMS_48}

    print(f"Running {n_simulations} Monte Carlo simulations...")
    for _ in tqdm(range(n_simulations)):
        standings = simulate_group_stage(groups, prob_table)

        advancing_teams = []
        third_placed = []
        for g_name, r_teams in standings.items():
            advancing_teams.extend(r_teams[:2])
            third_placed.append(r_teams[2])

        third_placed.sort(key=lambda x: elo_proxy[x], reverse=True)
        advancing_teams.extend(third_placed[:8])
        np.random.shuffle(advancing_teams)

        winner = simulate_knockout(advancing_teams, prob_table)
        champions[winner] += 1

    results = [{'Team': t, 'Probability (%)': (c / n_simulations) * 100}
               for t, c in champions.items()]
    res_df = pd.DataFrame(results).sort_values('Probability (%)', ascending=False)
    res_df.to_csv('champion_probabilities.csv', index=False)
    print("Simulation complete. champion_probabilities.csv saved.")
    print(res_df.head(10).to_string(index=False))


if __name__ == "__main__":
    run_simulation(10000)
