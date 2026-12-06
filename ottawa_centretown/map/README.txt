Ottawa Centretown Map

1. Sources

Road data: OpenStreetMap (OSM), downloaded through Overpass.
Selected bounds: longitude -75.715 to -75.680; latitude 45.400 to 45.425.
Conversion, editing and simulation: Eclipse SUMO 1.28.0 (netconvert/NetEdit).
Attribution: OpenStreetMap contributors, https://www.openstreetmap.org/copyright

2. Map processing

Initial manual preparation
- Selected and downloaded the area, converted it to a passenger-car network.
- Inspected lane counts, junctions and signal phases in NetEdit. 
- Import settings excluded motorways, disabled U-turns and generated static signals.
- The initial conversion is preserved as centretown_raw.net.xml. 

Codex-assisted processing
Codex helped inspect source data, make corrections difficult to check manually, and validate the network.
- Restored the Nicholas/Mackenzie King connection and allowed Wellington turns.
- Separated two incorrectly merged Queen Elizabeth/Delaware/Robert junctions.
- Removed three obsolete lane-arrow tags.
- Applied turn restrictions for a non-holiday weekday at 12:00, fixing one road-rule scenario for all experiments.
- Removed prohibited turns and U-turns; recorded 13 via-way restrictions for route filtering.
- Corrected overlapping or reversed junction geometry at 21 nodes.

Validation after processing
These map checks are separate from the driving-model experiments.
- Checked 3,339 road-pair movements against source paths and 173 signal controllers for green phases.
- Default SUMO vehicles completed all 3,339 movement checks and 150 map-check routes individually.
- The 150 map-check routes also completed with interacting vehicles, without reported collisions.
- Scanned all passenger lanes and connections; no connection gaps above 0.10 m or heading changes above 120 degrees remained.

Retained issues and reasons
- Boundary, transit and non-road warnings: outside the selected passenger-car network.
- Missing numeric speed limits use a 50 km/h fallback.
- Signal timings are generated, not measured.
- Turn-arrow and lane-entry warnings: retain source lane counts and legal turns; reject unsuitable endpoints and infeasible lane paths.
- Narrow lanes: retain source widths; exclude paths narrower than the ego vehicle.
- Junction offsets, sharp bends and reduced connection speeds: retain source geometry and speeds where evidence does not justify changes.
- Duplicate points are skipped when building driving paths.

Why it is sufficient for the planned experiment
- The map supports connected short, medium and long routes with signals and interacting traffic.
- Route sampling checks connectivity, endpoint suitability, source restrictions and lane-path feasibility before model evaluation.

3. Important files

- map/centretown_raw.osm: original downloaded OSM data.
- map/centretown_raw.net.xml: initial SUMO conversion before processing.
- map/centretown.net.xml: final network used in the experiments.
- map/source.json: source, bounds, assumptions and map hashes.
- map/validation/validation_summary.json: final map hash and validation summary.
- map/validation/connectivity.json: connectivity data for endpoint selection.
- map/validation/source_paths.json: source road paths used to check route restrictions.
- map/validation/route_constraints.json: via-way restrictions for route filtering.

Detailed warning reviews, intermediate files, and correction records are retained locally.