# Observation and control interface

Run all commands below from the repository root. The saved-decision viewer requires Python only.

```sh
python3 simulation/replay.py --task 6 --seed 26 --model astra --arm E
```

To select a later seed 26 D or E trial, append --repeat 2 or --repeat 3. For example, task 6, seed 26, model astra, arm D, repeat 2 shows a 32-decision failure. Without a repeat argument the viewer selects the first trial.

## Interface tests

Install NumPy and OpenCV in a separate environment. The tests check the RGB candidate detector on all three stored frames, missing and inconsistent depth patches, coordinate backprojection, the per-arm action limits and the text reaching each interface.

```sh
python3 -m pip install numpy opencv-python-headless
python3 simulation/test_interface.py -v
```

## Optional physics replay

This additional path requires a compatible installation of the historical robot stack. The original setup used Linux, LIBERO, MuJoCo, robosuite, cap_harness with seeded LIBERO registry and adapter modules, Inspect Robots with inspect_robots_agent and inspect_robots_libero, NumPy, OpenCV, Pillow, imageio and an FFmpeg backend. The two workers can use separate Python environments. Set LIBERO_PYTHON to the simulation interpreter if it differs from the controller interpreter. Exact dependency revisions are unavailable. Replay was checked in the original Linux environment using the packaged control logic. Portability to a clean installation has not been tested.

```sh
python3 simulation/replay.py --task 6 --seed 26 --model astra --arm E --simulate
```

The controller creates a fresh run directory under replays/ and refuses to overwrite it. It checks the starting state before replaying the stored commands. The viewer warns on mismatched camera hashes. A replay compares outcome and counts, without making any model requests. Replay wall time does not reproduce recorded deliberation. Historical free-text notes have been omitted. For task 6 Astra E and task 8 Sol C on seed 26, we separately compared the logs at all 21 executed target boundaries. End-effector and bowl positions, stable streaks and total tick counts matched. The default replay command checks only the starting fingerprints and final counts and outcome. No bitwise comparison of the entire simulation is implied.

- control.py receives a structured command, applies the pose interpolation tool, sends low-level actions to the simulator and controls interruptions.
- sim.py contains the paused 20 Hz environment and success protocol. The Goal variant checks the predicate without a release gate. The simulator writes offline evaluation labels to separate files.
- geometry.py implements the candidate and sparse-depth calculation. The sensor coordinates use the camera convention in the paper.
- spatial.py and prompt.py implement calibration, per-frame point lists, action schemas and the prompts for the six interfaces.

The packaged scripts combine the original Spatial and Goal branches, replace host-dependent interpreter paths, select H depth directly and omit the account client. The historical controller used the episode's own context, high effort, default service speed and disabled external tools. Reproducing fresh decisions would require access to the original model endpoints and clients. Nothing in this package initiates such a request.
