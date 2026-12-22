from dataclasses import dataclass
import math

@dataclass
class Coordinate:
    latitude: float
    longitude: float

def validate_coordinate(coord: Coordinate) -> bool:
    '''Validates that a coordinate is a valid latitude and longitude'''
    return coord.latitude >= -90.0 and coord.latitude <= 90.0 and coord.longitude >= -180.0 and coord.longitude <= 180.0

def 

def calculate_geo_score(d: float) -> float:
    '''Calculates GeoGuessr Score based on distance to actual location'''
    return 0.0

def calculate_haversine(coord: Coordinate) -> float:
    a = math.sin()