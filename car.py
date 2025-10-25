# car.py
import math
import random
from typing import List, Tuple, Optional
from parking_lot import Spot # Import new Spot

class Car:
    def __init__(self, cid: int, entry_point: Tuple[float, float], 
                 vehicle_type: str = 'regular', energy_model: str = 'gas', 
                 speed: float = 1.5):
        self.cid = cid
        self.x, self.y = entry_point
        self.start_pos = entry_point
        
        self.vehicle_type = vehicle_type  # 'regular', 'compact', 'handicap', 'ev'
        self.energy_model = energy_model  # 'gas', 'ev'
        
        self.assigned_spot: Optional[Spot] = None
        self.speed = speed
        self.waypoints: List[Tuple[float, float]] = []
        self.state = 'entering'  # entering -> driving -> parking -> parked -> leaving -> exited
        self.park_timer = 0.0

    def set_waypoints(self, wpts: List[Tuple[float, float]]):
        """Sets a new list of waypoints for the car to follow."""
        self.waypoints = list(wpts)

    def step(self, dt: float = 0.2):
        """Advances the car's state and position by one time step."""
        if self.state == 'exited':
            return

        # --- State: Parked ---
        if self.state == 'parked':
            self.park_timer -= dt
            if self.park_timer <= 0:
                self.state = 'leaving'
                # Waypoints for leaving will be set by the simulator
            return

        # --- State: No Waypoints ---
        if not self.waypoints:
            if self.state in ('entering', 'driving'):
                # Arrived at destination (spot)
                self.state = 'parking'
            elif self.state == 'leaving':
                # Arrived at exit
                self.state = 'exited'
            elif self.state == 'parking':
                # Finished parking maneuver
                self.state = 'parked'
                self.park_timer = random.uniform(10.0, 20.0) # Park for 10-20s
            return

        # --- State: Following Waypoints ---
        tx, ty = self.waypoints[0]  # Target waypoint
        dx = tx - self.x
        dy = ty - self.y
        dist_to_target = math.hypot(dx, dy)
        travel_dist = self.speed * dt

        if travel_dist >= dist_to_target - 1e-3:
            # Reached or overshot the waypoint
            self.x, self.y = tx, ty
            self.waypoints.pop(0)
        else:
            # Move towards the waypoint
            ratio = travel_dist / dist_to_target
            self.x += dx * ratio
            self.y += dy * ratio

    def is_compatible(self, spot: Spot) -> bool:
        """Checks if this car can park in the given spot."""
        st = spot.spot_type
        vt = self.vehicle_type
        
        if vt == 'handicap':
            return st == 'handicap'
        if vt == 'ev':
            return st in ('ev', 'regular', 'handicap') # EV can use others if desperate
        if vt == 'compact':
            return st in ('compact', 'regular', 'ev', 'handicap')
        if vt == 'regular':
            return st in ('regular', 'ev', 'handicap')
            
        return False