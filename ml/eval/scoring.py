import math
from ..geo.geo import Coordinate, validate_coordinate

def calculate_geo_score(distance: float) -> float:
    '''Calculates GeoGuessr Score based on distance to actual location'''
    return 5000 * math.pow(math.e, -distance/1492.7)

def calculate_haversine(guess: Coordinate, actual: Coordinate) -> float:
    '''Retruns haversine distance between two coordinates (in km)'''
    if not validate_coordinate(guess):
        raise ValueError("Guess coordinate out of range")
    if not validate_coordinate(actual):
        raise ValueError("Actual coordinate out of range")
    
    lat1 = math.radians(guess.latitude)
    lat2 = math.radians(actual.latitude)

    d_lat = math.radians(lat2 - lat1)
    d_long = math.radians(actual.longitude - guess.longitude)

    a = (math.sin(d_lat / 2) ** 2) + math.cos(lat1) * math.cos(lat2) * (math.sin(d_long / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a)))
    
    earth_radius = 6371 #km
    distance = earth_radius * c
    return distance