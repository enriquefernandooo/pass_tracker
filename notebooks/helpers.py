import numpy as np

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

    
