import numpy as np
import pandas as pd
from torch import nn

# create distance function for future feature for the baseline
def distance(a,b): # takes two points as [...,...] and measures the distance
    squared = (a[0] - b[0])**2 + (a[1] - b[1])**2
    return np.sqrt(squared)

# create nearest distance function
def nearest_distance(point, others): # return distance from point to the closest point in others
    distances = []
    if len(others) == 0:
        return None
    else:
        for o in others:
            distances.append(distance(point, o))
        return min(distances)

def split_players(players):
    teammates = []
    opponents = []
    
    for t in players:
        if t["actor"]:
            continue
        if t["teammate"]:
            teammates.append(t["location"])
        else:
            opponents.append(t["location"])
    return teammates, opponents

def angle(a,b):
    # return the angle of two points in radians
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return np.arctan2(dy, dx)

def find_target(start, pass_angle, teammates):
    # return the teammate closest to the pass direction and the angle difference
    if len(teammates) == 0:
        return None, None
    else:
        angles = []
        for t in teammates:
            angles.append(angle(start, t))

        differences = []
        diff = 0
        for a in angles:
            diff = abs(a - pass_angle) # because angles could be 179 to -179 it would show 358 but it would be 2
            if diff > np.pi:
                diff = 2 * np.pi - diff
            differences.append(diff)
    
        i = np.argmin(differences)

        return teammates[i], differences[i]

# create function for loading the finished data for models
FEATURES = ["start_x", "start_y", "pressure", "target_distance", "target_forward", "target_pressure"]
MAX_ANGLE_DIFF = 0.45

def load_splits(path="../data/passes_wc2022.csv"):
    """Load the passes, filter them and split them by match."""
    df = pd.read_csv(path)

    df_model = df[df["angle_diff"] <= MAX_ANGLE_DIFF].copy()

    df_model["target_forward"] = np.cos(df_model["target_angle"]) # cos turns the angle into "how far forward": 1 = forward, 0 = sideways, -1 = backward

    df_model = df_model.dropna(subset=FEATURES)

    # get match_id's
    match_ids = df["match_id"].unique().copy()

    # randomize the match_ids
    rng = np.random.default_rng(42)
    rng.shuffle(match_ids)

    train_ids = match_ids[:44]
    val_ids = match_ids[44:54]
    test_ids = match_ids[54:]

    df_train = df_model[df_model["match_id"].isin(train_ids)]
    df_val = df_model[df_model["match_id"].isin(val_ids)]
    df_test = df_model[df_model["match_id"].isin(test_ids)]

    return df_train, df_val, df_test


# Copies from 05_cnn as it will be reused
CELL = 2 # one zell on the field 
ROWS = 40 # 80 long on the y-axis / 2 = 40
COLS = 60 # 120 long on the x-axis / 2 = 60

def make_map(points):
    """Turn a list of [x, y] positions into a grid of zeroes and ones."""
    grid = np.zeros((ROWS, COLS), dtype=np.float32)
    for x, y in points:
        col = min(int(x / CELL), COLS - 1) # in which cell is the player -1 because of python [0,29]
        row = min(int(y / CELL), ROWS - 1) # in which cell is the player y coordinate min(..., ROWS-1) just in case 
        grid[row,col] += 1 # first y then x +1 if more players are in the same cell
    return grid

def make_image(teammates, opponents, ball, target):
    """Stack four maps into one image with four channels."""
    return np.stack([
        make_map(teammates),
        make_map(opponents),
        make_map([ball]), # only one point so we make it as a list as it expects a list
        make_map([target]), # same here
    ])

def build_cnn():
    """Build the untrained CNN."""
    return nn.Sequential(
        nn.Conv2d(4, 16, kernel_size=3, padding=1), # 4 images go in, 16 (neurons) filter checks that are 3x3 and padding so the edges get also checke
            nn.ReLU(),
            nn.MaxPool2d(2), # every map splits it in 2x2's so we can look further in the next round dimensions (20,30)
        
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # 16 from round1, 32 (neurons) filter trough again with 3X3 and padding for edges
            nn.ReLU(),
            nn.MaxPool2d(2), #dimensions (10,15)
        
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # ...
            nn.ReLU(),
            nn.MaxPool2d(2), # ...
        
            # now 64 maps that have patterns
            nn.Flatten(), # linear cant work with maps so need to flatten the data
            nn.Linear(64 * 5 * 7, 64), # 64 maps with 5x7 dims => 64 neurons
            nn.ReLU(),
            nn.Linear(64, 1),
    )