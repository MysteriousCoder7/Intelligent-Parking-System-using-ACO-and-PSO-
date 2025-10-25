# pso_assign.py
import random
import math
import copy

class Particle:
    def __init__(self, n_cars, n_spots, cost_matrix):
        self.n_cars = n_cars
        self.n_spots = n_spots
        self.cost_matrix = cost_matrix

        # Position: list of spot indices, e.g., [2, 0, 1]
        self.position = random.sample(range(n_spots), n_cars)
        self.cost = self._evaluate()
        
        self.pbest_position = self.position[:]
        self.pbest_cost = self.cost
        
        # Velocity: list of (car_idx, spot_idx) swaps
        self.velocity = []

    def _evaluate(self):
        """Calculates the cost of the current position."""
        total_cost = 0.0
        used_spots = set()
        for car_idx, spot_idx in enumerate(self.position):
            if spot_idx in used_spots:
                return float('inf') # Invalid assignment
            used_spots.add(spot_idx)
            
            cost = self.cost_matrix[car_idx][spot_idx]
            if math.isinf(cost):
                return float('inf') # Incompatible assignment
            total_cost += cost
        return total_cost

    def update_position(self):
        """Applies the velocity (swaps) to the position."""
        pos = self.position[:]
        used_spots = set(pos)
        
        for car_idx, new_spot_idx in self.velocity:
            if car_idx >= len(pos):
                continue

            old_spot_idx = pos[car_idx]
            
            if new_spot_idx == old_spot_idx:
                continue
            
            if new_spot_idx not in used_spots:
                # Simple swap
                pos[car_idx] = new_spot_idx
                used_spots.remove(old_spot_idx)
                used_spots.add(new_spot_idx)
            else:
                # New spot is in use, find who has it and swap
                try:
                    swap_car_idx = pos.index(new_spot_idx)
                    pos[car_idx] = new_spot_idx
                    pos[swap_car_idx] = old_spot_idx
                except ValueError:
                    pass # Should not happen

        self.position = pos
        self.cost = self._evaluate()


class PSOAssignment:
    def __init__(self, cost_matrix, n_particles=60, n_iters=50, w=0.7, c1=1.5, c2=1.5):
        self.cost_matrix = cost_matrix
        self.K = len(cost_matrix)
        self.M = len(cost_matrix[0]) if self.K > 0 else 0
        
        self.n_particles = n_particles
        self.n_iters = n_iters
        self.w = w   # Inertia
        self.c1 = c1 # Personal best coefficient
        self.c2 = c2 # Global best coefficient
        
        self.particles = []
        self.gbest_position = []
        self.gbest_cost = float('inf')

    def _create_velocity(self, current_pos, target_pos, r):
        """Creates a list of swaps to move current towards target."""
        velocity = []
        for car_idx in range(self.K):
            if random.random() < r and current_pos[car_idx] != target_pos[car_idx]:
                velocity.append((car_idx, target_pos[car_idx]))
        return velocity

    def solve(self):
        if self.K == 0:
            return [], 0, {}
        if self.M < self.K:
            return None, float('inf'), {} # Not enough spots

        # 1. Initialize particles
        self.particles = [Particle(self.K, self.M, self.cost_matrix) for _ in range(self.n_particles)]
        
        # 2. Find initial gbest
        for p in self.particles:
            if p.cost < self.gbest_cost:
                self.gbest_cost = p.cost
                self.gbest_position = p.position[:]
        
        best_found_at_iter = 0
        cost_curve = []

        # 3. Run iterations
        for it in range(self.n_iters):
            for p in self.particles:
                # Update pbest
                if p.cost < p.pbest_cost:
                    p.pbest_cost = p.cost
                    p.pbest_position = p.position[:]
                    
                    # Update gbest
                    if p.pbest_cost < self.gbest_cost:
                        self.gbest_cost = p.pbest_cost
                        self.gbest_position = p.pbest_position[:]
                        best_found_at_iter = it
            
            cost_curve.append(self.gbest_cost if self.gbest_cost != float('inf') else None)
            
            # Update velocity and position
            for p in self.particles:
                r1 = random.random() * self.c1
                r2 = random.random() * self.c2
                
                # v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
                # For discrete, velocity is a combination of swap lists
                
                # Inertia (keep % of old swaps)
                v_inertia = [swap for swap in p.velocity if random.random() < self.w]
                
                # Personal best (generate swaps towards pbest)
                v_personal = self._create_velocity(p.position, p.pbest_position, r1)
                
                # Global best (generate swaps towards gbest)
                v_global = self._create_velocity(p.position, self.gbest_position, r2)
                
                p.velocity = v_inertia + v_personal + v_global
                p.update_position()

        stats = {
            'best_found_at_iter': best_found_at_iter,
            'cost_curve': cost_curve
        }
        
        return self.gbest_position, self.gbest_cost, stats