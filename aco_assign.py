# aco_assign.py
# (This is the corrected version that returns 3 values)

import math, random

class ACOAssignment:
    def __init__(self, cost_matrix, n_ants=60, n_iters=50, alpha=1.0, beta=4.0, rho=0.15):
        self.cost = cost_matrix
        self.K = len(cost_matrix)
        self.M = len(cost_matrix[0]) if self.K>0 else 0
        self.n_ants = n_ants
        self.n_iters = n_iters
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.pher = [[1.0 for _ in range(self.M)] for __ in range(self.K)]

    def _heuristic(self, i, j):
        c = self.cost[i][j]
        if c <= 0 or math.isinf(c):
            return 1e-9
        return 1.0 / (c + 1e-9)

    def solve(self):
        best_assign = None
        best_cost = float('inf')
        
        # --- ADDITIONS FOR STATS ---
        best_found_at_iter = 0
        cost_curve = []
        # -------------------------
        
        heur = [[self._heuristic(i,j) for j in range(self.M)] for i in range(self.K)]
        
        for it in range(self.n_iters):
            ant_solutions = []
            ant_costs = []
            iter_best_cost = float('inf') # Track best cost *this* iteration
            
            for a in range(self.n_ants):
                assigned = [-1]*self.K
                used = [False]*self.M
                total_cost = 0.0
                for i in range(self.K):
                    candidates = [j for j in range(self.M) if not used[j] and not math.isinf(self.cost[i][j])]
                    if not candidates:
                        total_cost = float('inf')
                        assigned = None
                        break
                    scores = []
                    for j in candidates:
                        tau = (self.pher[i][j] ** self.alpha)
                        eta = (heur[i][j] ** self.beta)
                        scores.append(tau * eta)
                    s = sum(scores)
                    if s <= 0:
                        pick = random.choice(candidates)
                    else:
                        r = random.random() * s
                        cum = 0.0
                        pick = candidates[-1]
                        for idx, sc in enumerate(scores):
                            cum += sc
                            if r <= cum:
                                pick = candidates[idx]
                                break
                    assigned[i] = pick
                    used[pick] = True
                    total_cost += self.cost[i][pick]
                
                ant_solutions.append(assigned)
                ant_costs.append(total_cost)
                
                if total_cost < iter_best_cost:
                    iter_best_cost = total_cost

                if total_cost < best_cost and assigned is not None:
                    best_cost = total_cost
                    best_assign = assigned.copy()
                    # --- ADDITION FOR STATS ---
                    best_found_at_iter = it
                    # -------------------------

            # evaporate
            for i in range(self.K):
                for j in range(self.M):
                    self.pher[i][j] *= (1.0 - self.rho)
                    if self.pher[i][j] < 1e-6:
                        self.pher[i][j] = 1e-6
            # deposit
            for sol, cost_val in zip(ant_solutions, ant_costs):
                if sol is None or cost_val==float('inf'):
                    continue
                deposit = 1.0 / (cost_val + 1e-9)
                for i, j in enumerate(sol):
                    self.pher[i][j] += deposit
            
            # --- ADDITION FOR STATS ---
            # Record the best cost found *so far* at the end of this iteration
            cost_curve.append(best_cost if best_cost != float('inf') else None)
            # -------------------------

        # --- MODIFIED RETURN ---
        stats = {
            'best_found_at_iter': best_found_at_iter,
            'cost_curve': cost_curve
        }
        return best_assign, best_cost, stats
        # -------------------------