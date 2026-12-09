# Filteranalyse mit Turtlebotsimulation

ROS-2-Jazzy-Workspace zur Zustandsschätzung und Evaluation eines linearen Kalman-Filters (**KF**), eines **Extended Kalman Filters (EKF)** und eines **Partikelfilters (PF)** auf Basis von TurtleBot-Trajektorien in WSL2 (Ubuntu 24.04).

## Projektstruktur

- `src/turtlebot_estimation/turtlebot_estimation/`
  - Filter-Nodes: `kalman_filter_node.py`, `ekf_node.py`, `particle_filter_node.py`
  - Trajektorien-Nodes: `drive_straight.py`, `drive_circle.py`, `drive_custom_maneuver.py`
- Auswertungsskripte in `~/ros2_ws/`:
  - `evaluate_rmse.py`: Berechnet 2D-Positions-RMSE gegen `/odom` sowie Nachrichten-Kadenz (`mean`, `p95`, `max`) und schreibt `rmse_results.csv`.
  - `evaluate_runtime_cost.py`: Wertet Callback-Laufzeiten (`mean`, `median`, `p99`, `max`, kumulierte CPU-Zeit) aus `runtime_*.log` aus und schreibt `runtime_records.csv`.
  - `inspect_lag.py`: Analysiert Zeitabstände (`dt` in ms) und speichert Plots unter `lag_plots/`.
  - `plot_trajectories.py`: Erzeugt 2D-Trajektorien- und Fehlervergleiche unter `plots/`.
- `bag_*/`: Aufgezeichnete ROS-2-Rosbags (MCAP) für die Trajektorien (`straight`, `circle`, `custom`) und verschiedene Rauschparameter (`q`, `r`).
