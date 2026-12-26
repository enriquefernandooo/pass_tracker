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


    
