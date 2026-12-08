Ottawa Centretown PPO Experiment

1. Purpose
Evaluate the trained PPO controllers on the OpenStreetMap-based Ottawa Centretown network without retraining.
Examine route completion and failure reasons across different route lengths and traffic conditions.


2. Routes and scenarios
Reuse the 150 fixed routes from the SAC/Teacher experiment. No routes were removed or resampled.
Route length:
- Short: 300 - 800 m; 50 routes.
- Medium: 800 - 1,500 m; 50 routes.
- Long: 1,500 - 3,000 m; 50 routes.

Traffic conditions:
- No background traffic.
- Moderate mixed traffic.

Six scenarios, 300 episodes in total: 150 routes x 2 traffic conditions.
Signals are enabled in both conditions.
Each route keeps the same assigned seed across traffic conditions.
Road and lane sequences are unchanged. PPO turn references were prepared and frozen before formal driving.


3. PPO controllers
- models/ppo_sumo_steering.zip: controls steering.
- models/ppo_traffic_speed.zip: controls acceleration and braking.

The two controllers work together as one driver.
Model weights remain fixed. 


4. Success and failure
Success means reaching the route-progress target, 5 m before the driving path ends, without a failure flag.
Stopping at the destination is not required.

Failure flags: collision, out of lane, red-light violation, wrong way and timeout.
The PPO evaluator allows 0.05 m of vehicle-body boundary excess.
Timeout depends on route length and junction count, with an upper limit of 900 simulation seconds.


5. Files
- configs/: experiment settings and six scenarios.
- routes/: 150 fixed routes and PPO reference paths.
- ppo_env.py: Ottawa PPO environment.
- run_batch.py: batch evaluation.
- results/evaluation/: saved results and summary.
- results/visuals/: final charts and table.
