# simulator.py
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Arrow
from matplotlib.animation import FuncAnimation
import random
import math
import time
from typing import List

from parking_lot import ParkingLot
from car import Car
from cost_calculator import CostCalculator
from aco_assign import ACOAssignment
from pso_assign import PSOAssignment

class ParkingSimulator:
    def __init__(self, n_cars=12, solver_type='pso', plot=True):
        self.parking = self._build_complex_lot()
        self.cost_calc = CostCalculator(self.parking, w1=0.5, w2=0.3, w3=0.2)
        
        self.n_cars = n_cars
        self.solver_type = solver_type
        self.spawn_interval = 2.0
        self.last_spawn = -999.0
        self.time = 0.0
        
        self.all_cars: List[Car] = []
        self.active_cars: List[Car] = []
        self.completed = 0
        
        self.plot = plot
        if self.plot:
            self.fig, self.ax = plt.subplots(figsize=(16, 8))
            self._init_plot()
            
        # Stats for comparison
        self.stats = {
            'total_assignments': 0,
            'total_cost_assigned': 0.0,
            'total_solver_runtime': 0.0,
            'solver_runs': 0,
            'success_rate_runs': 0,
            'convergence_iters': [],
            'best_costs': []
        }

    def _build_complex_lot(self) -> ParkingLot:
        """Creates the complex lot layout as requested."""
        lot = ParkingLot()

        # Define main lane nodes
        n = lot.add_lane([(0, 0), (20, 0), (40, 0), (50, 5), (50, 20)])
        n0, n1, n2, n3, n4 = n
        
        # Add a "turn" - a new section
        n_upper = lot.add_lane([(20, 15), (40, 15)])
        n5, n6 = n_upper
        lot._add_edge(n1, n5) # Connect main lane to upper lane
        lot._add_edge(n2, n6)
        
        # Add spot sections
        lot.add_spot_grid(n0, n1, n_spots=8, side='bottom', spot_type='regular')
        lot.add_spot_grid(n1, n2, n_spots=8, side='bottom', spot_type='regular')
        lot.add_spot_grid(n0, n1, n_spots=8, side='top', spot_type='compact')
        lot.add_spot_grid(n1, n2, n_spots=8, side='top', spot_type='compact')
        
        lot.add_spot_grid(n5, n6, n_spots=10, side='top', spot_type='ev')
        lot.add_spot_grid(n3, n4, n_spots=6, side='left', spot_type='handicap')
        
        # Add multiple entries and exits
        lot.add_entry(name='Main_Entry', pos=(-2, 0), connect_to_node_id=n0)
        lot.add_entry(name='Side_Entry', pos=(20, 17), connect_to_node_id=n5)
        
        lot.add_exit(name='Main_Exit', pos=(52, 20), connect_from_node_id=n4)
        lot.add_exit(name='Side_Exit', pos=(40, -2), connect_from_node_id=n2)
        
        return lot

    def _init_plot(self):
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_title(f"Parking Lot Simulation — {self.solver_type.upper()} Assignment")
        self.ax.set_xlabel("meters")
        self.ax.set_ylabel("meters")

        # Draw lanes
        for u, connections in self.parking.edges.items():
            for v, dist in connections:
                x1, y1 = self.parking.nodes[u]
                x2, y2 = self.parking.nodes[v]
                self.ax.plot([x1, x2], [y1, y2], color='gray', linestyle='--', linewidth=0.8)

        # Draw spots
        for spot in self.parking.spots.values():
            w, h = spot.w, spot.h
            rect = Rectangle((spot.x - w/2, spot.y - h/2), w, h, 
                             fill=False, linewidth=1.0, 
                             angle=spot.angle, rotation_point='center')
            self.ax.add_patch(rect)

        # Draw entries/exits
        for name, (x, y) in self.parking.entries.items():
            self.ax.text(x, y + 0.5, name, color='green', weight='bold')
            self.ax.add_patch(Circle((x,y), 1.0, color='green', fill=False))
        for name, (x, y) in self.parking.exits.items():
            self.ax.text(x, y + 0.5, name, color='red', weight='bold')
            self.ax.add_patch(Circle((x,y), 1.0, color='red', fill=False))

        self.ax.autoscale_view()
        self.car_artists = {}
        self.status_text = self.ax.text(0.01, 0.97, "", transform=self.ax.transAxes, va='top')

    def spawn_car(self):
        if len(self.all_cars) >= self.n_cars:
            return False

        cid = len(self.all_cars)
        
        # Spawn at a random entry
        entry_name = random.choice(list(self.parking.entries.keys()))
        entry_pos = self.parking.entries[entry_name]
        
        # Spawn different car types
        r = random.random()
        if r < 0.1:
            v_type, e_model = 'handicap', 'gas'
        elif r < 0.3:
            v_type, e_model = 'ev', 'ev'
        elif r < 0.6:
            v_type, e_model = 'compact', 'gas'
        else:
            v_type, e_model = 'regular', 'gas'
            
        car = Car(cid, entry_point=entry_pos, vehicle_type=v_type, energy_model=e_model,
                  speed=1.8 + random.random()*0.7)
        
        self.all_cars.append(car)
        self.active_cars.append(car)
        
        if self.plot:
            circ = Circle((car.x, car.y), 0.6, fill=True, alpha=0.9, 
                          color=plt.cm.jet(cid / max(1, self.n_cars)))
            self.ax.add_patch(circ)
            self.car_artists[car.cid] = circ
        return True

    def run_assignment_solver(self):
        """Runs the selected solver (ACO or PSO) for unassigned cars."""
        unassigned_cars = [c for c in self.active_cars if c.state == 'entering' and not c.waypoints]
        if not unassigned_cars:
            return

        free_spots = [s for s in self.parking.spots.values() if not s.occupied]
        
        K = len(unassigned_cars)
        M = len(free_spots)
        if K == 0 or M < K:
            return # Not enough spots or no cars waiting

        # 1. Build the complex cost matrix
        cost_matrix, path_map = self.cost_calc.build_cost_matrix(unassigned_cars, free_spots)

        # 2. Run the selected solver
        t_start = time.perf_counter()
        if self.solver_type == 'aco':
            solver = ACOAssignment(cost_matrix, n_ants=40, n_iters=30, alpha=1.0, beta=4.0, rho=0.15)
        elif self.solver_type == 'pso':
            solver = PSOAssignment(cost_matrix, n_particles=40, n_iters=30, w=0.7, c1=1.5, c2=1.5)
        else:
            raise ValueError(f"Unknown solver type: {self.solver_type}")
        
        assignment, best_cost, stats = solver.solve()
        t_end = time.perf_counter()

        # 3. Record statistics
        self.stats['solver_runs'] += 1
        self.stats['total_solver_runtime'] += (t_end - t_start)
        if assignment is not None and best_cost != float('inf'):
            self.stats['success_rate_runs'] += 1
            self.stats['total_assignments'] += len(assignment)
            self.stats['total_cost_assigned'] += best_cost
            self.stats['convergence_iters'].append(stats.get('best_found_at_iter', 0))
            self.stats['best_costs'].append(best_cost)

        # 4. Assign paths to cars
        if assignment:
            for car_idx, spot_idx in enumerate(assignment):
                car = unassigned_cars[car_idx]
                spot = free_spots[spot_idx]
                
                # Check for race condition (e.g., spot just got taken)
                if spot.occupied:
                    continue # Car will try again next cycle

                spot.occupied = True
                spot.car_id = car.cid
                car.assigned_spot = spot
                car.state = 'driving'
                
                # Set the complex waypoints from the path map
                waypoints = path_map.get((car_idx, spot_idx), [])
                car.set_waypoints(waypoints)

    def update(self, frame_num=0, dt=0.05): # <-- CHANGED from 0.2 to 0.05
        """Main simulation loop step."""
        self.time += dt
        
        # 1. Spawn new cars
        if self.time - self.last_spawn >= self.spawn_interval:
            if self.spawn_car():
                self.last_spawn = self.time
        
        # 2. Run assignment for waiting cars
        if frame_num % 20 == 0: # Run solver every 20 frames (1s)
            self.run_assignment_solver()

        # 3. Update all active cars
        remove_list = []
        for c in self.active_cars:
            prev_state = c.state
            c.step(dt) # Pass the smaller dt to the car

            # Car just finished parking and is now 'leaving'
            if prev_state == 'parked' and c.state == 'leaving':
                if c.assigned_spot:
                    self.parking.spots[c.assigned_spot.sid].occupied = False
                    self.parking.spots[c.assigned_spot.sid].car_id = None
                    
                    # Find path to closest exit
                    exit_pos = min(self.parking.exits.values(),
                                 key=lambda pos: math.hypot(pos[0]-c.x, pos[1]-c.y))
                    
                    path_data = self.parking.find_path((c.x, c.y), exit_pos)
                    if path_data:
                        c.set_waypoints(path_data[0])
            
            # Car has reached exit
            if c.state == 'exited':
                remove_list.append(c)
                self.completed += 1
        
        # Check for simulation end (for headless mode)
        if self.completed >= self.n_cars and not self.active_cars:
            return False # Signal to stop
            
        return True # Signal to continue

    def _draw(self):
        """Update matplotlib artists for animation."""
        if not self.plot:
            return
            
        for car in self.all_cars:
            art = self.car_artists[car.cid]
            art.center = (car.x, car.y)
            if car.state == 'exited':
                art.set_visible(False)
            else:
                art.set_visible(True)

        status = f"Time: {self.time:.1f}s | Solver: {self.solver_type.upper()}\n"
        status += f"Active Cars: {len(self.active_cars)} | Parked: {len([s for s in self.parking.spots.values() if s.occupied])}\n"
        status += f"Completed Exits: {self.completed} / {self.n_cars}"
        self.status_text.set_text(status)
        
        return list(self.car_artists.values()) + [self.status_text]

    def run_headless(self, total_time=150.0):
        """Run the simulation without animation to gather stats quickly."""
        dt = 0.05 # <-- CHANGED from 0.2 to 0.05
        frame = 0
        while self.time < total_time:
            keep_running = self.update(frame, dt)
            if not keep_running:
                break # All cars finished
            frame += 1
        return self.stats

    def animate(self, total_time=120.0):
        """Run the simulation with animation."""
        dt = 0.05 # Define dt here
        frames = int(total_time / dt)
        
        def anim_step(frame):
            # Pass the correct dt to update
            self.update(frame, dt=dt) 
            return self._draw()
            
        # Match interval to dt (0.05s = 50ms)
        anim = FuncAnimation(self.fig, anim_step, frames=frames, interval=50, blit=True, repeat=False)
        return anim