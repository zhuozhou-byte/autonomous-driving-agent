Ottawa Centretown SAC/Teacher Experiments

1. Purpose
Evaluate the trained SAC policy on an OpenStreetMap-based Ottawa Centretown network without retraining.
Compare it with the project's rule-based Teacher across different route lengths and traffic conditions.


2. Routes and scenarios
The test set contains 150 fixed routes. 

Route length:
- Short: 300 - 800 m; 50 routes.
- Medium: 800 - 1,500 m; 50 routes.
- Long: 1,500 - 3,000 m; 50 routes.

Traffic conditions:
- No background traffic.
- Moderate mixed traffic.

Six scenarios in total. Signals remain enabled in both conditions.
Start and end road edges are randomly sampled. 
SUMO plans the connecting road route, and the lane planner builds the driving path.
Routes are checked for connectivity, endpoint suitability, turn restrictions and lane-path feasibility. 
Duplicate and initial development routes are excluded. Selection does not depend on driver performance.


3. Drivers and comparison
- SAC: the existing models/sac_dense_traffic.zip.
- Teacher: the existing rule-based teacher_action() controller, used as the baseline.

There are 600 episodes: 150 routes x 2 traffic conditions x 2 drivers.
Both drivers use the same routes and assigned random seeds. Success means arrival without failure flags.
We compare success counts/rates, failure flags and paired outcomes on the same route and scenario. 


4. Files
- configs/: experiment settings and six scenarios.
- routes/test_routes.json: 150 fixed test routes.
- run_batch.py: batch evaluation.
- results/evaluation/: saved results and summary.
- results/visuals/: result tables and charts.
- results/test_route_check/: route coverage and characteristics.