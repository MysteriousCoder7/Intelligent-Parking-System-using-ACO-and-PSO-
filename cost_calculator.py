# cost_calculator.py
import math
from typing import List, Dict, Tuple
from car import Car
from parking_lot import ParkingLot, Spot

class CostCalculator:
    def __init__(self, lot: ParkingLot, w1: float = 0.5, w2: float = 0.3, w3: float = 0.2):
        self.lot = lot
        # Weights for f = w1*L + w2*T + w3*E
        self.w_dist = w1  # L(xi) - Distance
        self.w_turn = w2  # T(xi) - Turns
        self.w_energy = w3 # E(xi) - Energy
        
        self.path_cache: Dict[Tuple[int, int], Dict] = {} # (car.cid, spot.sid) -> path_data

    def _calculate_energy_cost(self, car: Car, distance: float, turns: int) -> float:
        """Calculates E(xi) based on car type, distance, and turns."""
        cost = 0.0
        if car.energy_model == 'ev':
            # EVs are efficient, cost is mainly distance
            cost = distance * 0.1
        elif car.energy_model == 'gas':
            # Gas cars waste fuel idling/turning
            cost = distance * 0.2 + turns * 0.5
        
        # Normalize roughly
        return cost / (1.0 + distance * 0.1) 

    def get_path_details(self, car: Car, spot: Spot) -> Dict:
        """
        Gets path details, using cache if available.
        Returns: {'waypoints': [...], 'distance': L, 'turns': T}
        """
        cache_key = (car.cid, spot.sid)
        if cache_key in self.path_cache:
            return self.path_cache[cache_key]

        start_pos = (car.x, car.y)
        # Path to the "entry" of the spot (the node it's attached to)
        spot_entry_pos = self.lot.nodes[spot.attached_node]
        
        path_data = self.lot.find_path(start_pos, spot_entry_pos)
        
        if path_data is None:
            return {'waypoints': [], 'distance': float('inf'), 'turns': float('inf')}
        
        waypoints, distance, turns = path_data
        
        # Add final maneuver from lane node to spot center
        waypoints.append((spot.x, spot.y))
        distance += math.hypot(spot.x - spot_entry_pos[0], spot.y - spot_entry_pos[1])
        
        result = {'waypoints': waypoints, 'distance': distance, 'turns': turns}
        self.path_cache[cache_key] = result
        return result

    def calculate_total_cost(self, car: Car, spot: Spot) -> Tuple[float, Dict]:
        """
        Calculates the full f(xi) cost for a single car-spot pair.
        Returns: (total_cost, path_data_dict)
        """
        # 1. Check compatibility
        if not car.is_compatible(spot):
            return (float('inf'), {'waypoints': [], 'distance': float('inf'), 'turns': float('inf')})
        
        # 2. Get Path details L(xi) and T(xi)
        path_data = self.get_path_details(car, spot)
        L = path_data['distance']
        T = path_data['turns']
        
        if L == float('inf'):
            return (float('inf'), path_data)
            
        # 3. Calculate Energy cost E(xi)
        E = self._calculate_energy_cost(car, L, T)
        
        # 4. Calculate final cost f(xi)
        cost = (self.w_dist * L) + (self.w_turn * T) + (self.w_energy * E)
        
        return (cost, path_data)

    def build_cost_matrix(self, cars: List[Car], spots: List[Spot]) -> Tuple[List[List[float]], Dict[Tuple[int, int], List]]:
        """
        Builds the complete cost matrix for the assignment problem.
        
        Returns:
        - cost_matrix: [car_idx][spot_idx] -> total_cost
        - path_map: {(car_idx, spot_idx): [waypoints, ...]}
        """
        cost_matrix = []
        path_map = {}
        
        self.path_cache.clear() # Clear cache for new batch

        for i, car in enumerate(cars):
            row = []
            for j, spot in enumerate(spots):
                cost, path_data = self.calculate_total_cost(car, spot)
                row.append(cost)
                path_map[(i, j)] = path_data['waypoints']
            cost_matrix.append(row)
            
        return cost_matrix, path_map