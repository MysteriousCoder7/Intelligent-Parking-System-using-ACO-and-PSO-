
from simulator import ParkingSimulator
import matplotlib.pyplot as plt

def run_gui():
    sim = ParkingSimulator(n_cars=12, cols=8)
    anim = sim.animate(total_time=60.0)
    plt.show()

if __name__ == "__main__":
    run_gui()
