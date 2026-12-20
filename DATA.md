# Data dictionary

An episode key combines split, task, seed, model and arm. Calls start at one. The local Spatial task IDs 2, 6 and 8 mean center, cookie box and plate respectively. The Goal IDs 0, 5 and 7 mean drawer, plate pushing and stove. The six disjoint splits are development (36), holdout (54), single_depth (18), goal_probe (13), repeat2 (12) and repeat3 (12). The primary grid uses holdout. The four-condition comparison uses holdout and single_depth. For the three-trial analysis, use seed 26 D and E in holdout for trial one, then repeat2 and repeat3. The follow-up collected all repeated trials after trial one and the seed 27 and 28 single_depth rows.

| Data file | Fields and units |
| --- | --- |
| episodes.csv | Episode outcome, terminal reason, number of visible decisions, executed waypoints, wall and simulated seconds, client tokens and two initial-state fingerprints |
| calls.csv | Requested and executed batch size, response type, inclusive wait, client request, measured motion and settling seconds, simulated ticks, largest stable streak recorded at a waypoint boundary in this decision, client token usage and observed retry events |
| decisions.jsonl | Ordered action names and every requested target, including targets that were never executed after success. Unspecified target fields inherit the last measured state. The original free-text notes were removed. |
| commands.csv | Main executed targets in meters, orientation columns, gripper command, measured close flag, evaluated bowl elevation in mm and stable ticks. The within-call index is k and the episode waypoint index is j. |
| checksums.csv | Main initial fingerprints for raw camera frames, the marked fixed image and the initial state file. A count of retained depth files is provided. State-file and raw-array hashes use different serializations. |
| starts.csv | Main initial object positions in mm, used only for the retrospective layout comparison |
| tracking.csv | Main target and measured XYZ coordinates in mm, Euclidean endpoint error, commanded distance from the previous measured position, gripper gap, movement and holding ticks |
| followup_poses.csv | Executed targets in the 18 single_depth and 24 additional repeated runs. Requested and measured XYZ, Euclidean endpoint error, bowl height change in mm, closed state, success streak and ticks. |
| placement.csv | Offline terminal bowl and plate reference points and horizontal separation, peak bowl elevation at waypoint boundaries in mm, predicate and streak information for 96 Spatial episodes excluding development. |
| collection_order.csv | Completed follow-up runs in collection order with the initial marked-view hash. The order of the D and E runs is reversed within each model and layout between repeats 2 and 3. |
| followup_usage.csv | Episode or interruption count, submitted requests, recorded responses, known client tokens and observed retries in the follow-up. A missing response has unknown usage. |
| replay_audit.csv | Two replays using the original installation. Hash and streak matches, tick totals and largest absolute position differences at waypoint boundaries in mm. |
| cabinet.csv | First B error over 50 mm per cookie-box run. Columns compare the original error with one more second of holding with and without simulated cabinet collision. All values are in mm. |
| hold.csv | Additional selected replay without sampled contact, in mm |
| scene2.png, scene6.png, scene8.png | Fixed view from the first recorded video frame of seed 26 Astra B, one per layout. These are compressed video illustrations. |

A time field ending in _s is in seconds. Request time is part of the inclusive wait. Simulation time includes movement and ten hold steps per executed waypoint at 20 Hz. Cached reads are included in input. Reasoning tokens are included in output. Total tokens equal input plus output. Cache-write counts are the client fields as reported. These figures do not represent an API invoice.

The counter G sums max(0, executed minus one) per decision. Z counts responses with zero executed targets. Thus N equals W minus G plus Z. In a failed episode all calls still enter the numerator of calls per success. A missing ratio indicates zero successes. The primary analysis retains both models in each layout-and-seed cluster and enumerates all 19,683 stratified ordered bootstrap draws. This measures sensitivity within the observed layouts only.

The geometry, replay and controller-error labels are available for diagnosis. The online prompt contains no object ground truth, evaluator outcome, filename fingerprints or decision labels from other trajectories. The records are for simulated manipulation only.

## Retrospective budgets for the additional D and E trials

Each row of results/repeat_cutoffs.csv describes 12 episodes at one cutoff b. The observed_calls column sums calls up to b or observed termination, whichever comes first. For capped_cost, a task that achieved stable success by b contributes its actual number of calls. Every other task contributes b, including a failed early declaration. Equivalently, sum the number of tasks still unsolved immediately before decisions 1 through b. A task completed on decision b contributes b to the cost and one to solved. Always read both columns. These are offline calculations on the same 35-call trajectories. They do not simulate new decisions or measure additional requests.
