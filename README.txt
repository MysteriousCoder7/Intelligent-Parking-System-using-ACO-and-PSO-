
Final Parking Simulation Project (ACO-based assignment)
======================================================

Files:
- parking_lot.py   : parking spot layout & helper functions
- car.py           : simple car model (waypoints & states)
- aco_assign.py    : ACO optimizer for batch car -> spot assignment
- simulator.py     : simulator + Matplotlib animation (integrates ACO)
- demo_gui.py      : entry point to run the simulation

How to run:
1) Ensure you have Python 3 and matplotlib installed.
2) From the project directory run:
   python3 demo_gui.py
   The simulation window will open and run for ~60 seconds by default.

Notes:
- The ACO module minimizes total travel distance for currently unassigned driving cars.
- You can tweak parameters in simulator.py (n_cars, spawn_interval) and aco_assign.py (n_ants, n_iters).
