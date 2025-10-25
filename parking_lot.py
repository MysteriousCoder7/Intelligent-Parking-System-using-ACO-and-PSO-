# parking_lot.py
from typing import List, Tuple, Dict, Optional
import math
import heapq

class Spot:
    """Represents a single parking spot."""
    def __init__(self, sid: int, x: float, y: float, w: float, h: float, 
                 spot_type: str = 'regular', angle: float = 90.0):
        self.sid = sid
        self.x = x  # center x
        self.y = y  # center y
        self.w = w
        self.h = h
        self.spot_type = spot_type  # 'regular', 'compact', 'handicap', 'ev'
        self.angle = angle  # Angle relative to horizontal (90=perpendicular)
        self.occupied = False
        self.car_id: Optional[int] = None
        self.attached_node: Optional[int] = None # Node ID it's connected to

    def __repr__(self) -> str:
        status = f"Occupied by: {self.car_id}" if self.occupied else "Free"
        return f"<Spot {self.sid} ({self.spot_type}) at ({self.x:.1f}, {self.y:.1f}) - {status}>"

class ParkingLot:
    """
    A graph-based parking lot for complex layouts.
    Manages spots, entries, exits, and the navigation graph (lanes).
    """
    
    # Spot dimensions [width, height]
    SPOT_DIMS = {
        'regular': (2.5, 5.0),
        'compact': (2.2, 4.5),
        'handicap': (3.5, 5.0),
        'ev': (2.5, 5.0),
    }

    def __init__(self):
        self.spots: Dict[int, Spot] = {}
        self.entries: Dict[str, Tuple[float, float]] = {}
        self.exits: Dict[str, Tuple[float, float]] = {}
        
        # Navigation graph
        self.nodes: Dict[int, Tuple[float, float]] = {} # {node_id: (x, y)}
        self.edges: Dict[int, List[Tuple[int, float]]] = {} # {from_node: [(to_node, cost), ...]}
        
        self.next_sid = 0
        self.next_node_id = 0

    def add_entry(self, name: str, pos: Tuple[float, float], connect_to_node_id: int):
        """Adds a named entry point, connected to a specific graph node."""
        self.entries[name] = pos
        # Add a "zero-cost" edge from the entry point to its connected lane node
        entry_node_id = self._add_node(pos[0], pos[1])
        self._add_edge(entry_node_id, connect_to_node_id)

    def add_exit(self, name: str, pos: Tuple[float, float], connect_from_node_id: int):
        """Adds a named exit point, connected from a specific graph node."""
        self.exits[name] = pos
        exit_node_id = self._add_node(pos[0], pos[1])
        self._add_edge(connect_from_node_id, exit_node_id)

    def _add_node(self, x: float, y: float) -> int:
        """Internal helper to add a navigation node."""
        nid = self.next_node_id
        self.nodes[nid] = (x, y)
        self.edges[nid] = []
        self.next_node_id += 1
        return nid

    def _add_edge(self, n1: int, n2: int, bidirectional: bool = True):
        """Internal helper to add a navigation edge (lane)."""
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]
        dist = math.hypot(x2 - x1, y2 - y1)
        self.edges[n1].append((n2, dist))
        if bidirectional:
            self.edges[n2].append((n1, dist))

    def add_lane(self, node_list: List[Tuple[float, float]], bidirectional: bool = True) -> List[int]:
        """
        Adds a series of connected nodes to form a lane.
        Returns the list of node IDs created.
        """
        node_ids = []
        for (x, y) in node_list:
            node_ids.append(self._add_node(x, y))
        
        for i in range(len(node_ids) - 1):
            self._add_edge(node_ids[i], node_ids[i+1], bidirectional)
        return node_ids

    def add_spot_grid(self, 
                      start_node_id: int, 
                      end_node_id: int, 
                      n_spots: int, 
                      side: str, 
                      spot_type: str = 'regular'):
        """
        Adds a row of spots along the lane segment (start_node -> end_node).
        'side' can be 'left', 'right', 'top', 'bottom'.
        """
        x1, y1 = self.nodes[start_node_id]
        x2, y2 = self.nodes[end_node_id]
        
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length # Unit vector of the lane
        
        w, h = self.SPOT_DIMS.get(spot_type, self.SPOT_DIMS['regular'])
        
        # Perpendicular vector
        if side in ('left', 'right'):
            px, py = -uy, ux # 90 deg rotation
            spot_w, spot_h = w, h
            offset = h / 2.0
            if side == 'right':
                px, py = uy, -ux
        elif side in ('top', 'bottom'):
            px, py = -uy, ux
            spot_w, spot_h = h, w # Spots are parallel to lane
            offset = w / 2.0
            if side == 'bottom':
                px, py = uy, -ux
        else:
            raise ValueError(f"Unknown side: {side}")

        for i in range(n_spots):
            # Position along the lane
            frac = (i + 0.5) / n_spots
            lane_x = x1 + dx * frac
            lane_y = y1 + dy * frac
            
            # Center of the spot
            spot_x = lane_x + px * offset
            spot_y = lane_y + py * offset
            
            sid = self.next_sid
            angle = math.degrees(math.atan2(uy, ux))
            if side in ('left', 'right'):
                angle += 90

            spot = Spot(sid, spot_x, spot_y, spot_w, spot_h, spot_type, angle)
            
            # Find closest node on this segment to "attach" the spot
            dist_to_start = math.hypot(lane_x - x1, lane_y - y1)
            dist_to_end = math.hypot(lane_x - x2, lane_y - y2)
            attached_node_id = start_node_id if dist_to_start < dist_to_end else end_node_id
            spot.attached_node = attached_node_id

            self.spots[sid] = spot
            self.next_sid += 1

    def find_path(self, start_pos: Tuple[float, float], end_pos: Tuple[float, float]) -> Optional[Tuple[List[Tuple[float, float]], float, int]]:
        """
        Finds the shortest path between two (x,y) coordinates using the graph.
        Uses Dijkstra's algorithm.
        Returns: (list_of_waypoints, total_distance, number_of_turns)
        """
        
        # 1. Find nearest graph nodes to start and end
        start_node = min(self.nodes.keys(), key=lambda nid: math.hypot(self.nodes[nid][0] - start_pos[0], self.nodes[nid][1] - start_pos[1]))
        end_node = min(self.nodes.keys(), key=lambda nid: math.hypot(self.nodes[nid][0] - end_pos[0], self.nodes[nid][1] - end_pos[1]))

        if start_node == end_node:
            return ([start_pos, end_pos], math.hypot(end_pos[0]-start_pos[0], end_pos[1]-start_pos[1]), 0)

        # 2. Run Dijkstra
        dist = {nid: float('inf') for nid in self.nodes}
        prev = {nid: None for nid in self.nodes}
        pq = [(0, start_node)] # (cost, node_id)
        dist[start_node] = 0

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if u == end_node:
                break
                
            for v, weight in self.edges[u]:
                if dist[u] + weight < dist[v]:
                    dist[v] = dist[u] + weight
                    prev[v] = u
                    heapq.heappush(pq, (dist[v], v))
        
        # 3. Reconstruct path
        path_nodes = []
        curr = end_node
        while curr is not None:
            path_nodes.append(curr)
            curr = prev[curr]
        path_nodes.reverse()

        if not path_nodes or path_nodes[0] != start_node:
            return None # No path found
            
        # 4. Convert node IDs to (x,y) waypoints
        waypoints = [start_pos] + [self.nodes[nid] for nid in path_nodes] + [end_pos]
        
        # 5. Calculate total distance and turns
        total_dist = 0
        turns = 0
        if len(waypoints) < 2:
            return (waypoints, 0, 0)
            
        for i in range(len(waypoints) - 1):
            x1, y1 = waypoints[i]
            x2, y2 = waypoints[i+1]
            total_dist += math.hypot(x2 - x1, y2 - y1)
        
        # Calculate turns
        for i in range(len(waypoints) - 2):
            x1, y1 = waypoints[i]
            x2, y2 = waypoints[i+1]
            x3, y3 = waypoints[i+2]
            
            v1_x, v1_y = x2 - x1, y2 - y1
            v2_x, v2_y = x3 - x2, y3 - y2
            
            # Dot product angle check
            dot = v1_x * v2_x + v1_y * v2_y
            mag1 = math.hypot(v1_x, v1_y)
            mag2 = math.hypot(v2_x, v2_y)
            
            if mag1 < 1e-6 or mag2 < 1e-6:
                continue # Skip zero-length segments
                
            cos_theta = dot / (mag1 * mag2)
            
            if cos_theta < 0.95: # More than ~18 degrees is a "turn"
                turns += 1
                
        return (waypoints, total_dist, turns)