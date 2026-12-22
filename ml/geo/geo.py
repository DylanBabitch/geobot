from dataclasses import dataclass

@dataclass(frozen=True)
class Coordinate:
    latitude: float
    longitude: float

def validate_coordinate(coord: Coordinate) -> bool:
    '''Validates that a coordinate is a valid latitude and longitude'''
    return coord.latitude >= -90.0 and coord.latitude <= 90.0 and coord.longitude >= -180.0 and coord.longitude <= 180.0