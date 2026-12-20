# Where Do the Calls Go?

**Waypoint Batching and Sparse Depth in Vision-Language Manipulation**  
Xiangyi Wang

This repository reproduces the empirical analysis of a simulation study and its follow-up. It includes 145 completed episodes, 1,529 structured decisions, 695 executed targets from the original 54 matched runs, further endpoint traces and two saved-command replay checks. All reported model decisions are historical. The analysis and tests do not call a cloud model.

## Recompute the paper

Use Python 3.9 or newer. Run these commands from the repository root with assertions enabled.

```sh
python3 analyze.py
python3 -m unittest -v test_offline
python3 typeset.py
python3 simulation/replay.py --task 6 --seed 26 --model astra --arm E
```

The first three commands require only the standard library. The last command prints the nine stored requests from the illustrated depth run and reports 12 executed targets. It does not start a simulator. On Windows, substitute `py -3` for `python3` if necessary.

For the figures, install ReportLab in an isolated environment. The archived PDFs were made with ReportLab 4.4.9 and its bundled Vera fonts.

```sh
python3 -m pip install -r requirements-figures.txt
python3 figures.py
```

Compare the outputs in `results/`, `tables/` and `figures/` with the files in this repository. To rebuild the paper, copy the generated table and figure directories into the separate LaTeX source tree. All published numbers are descriptive of the logged runs.

| File | What it contains |
| --- | --- |
| `results/summary.csv` | Every split, main model and layout totals, and the matched seed 26 subset |
| `results/comparisons.csv` | Paired changes in decisions, grouped targets and executed waypoints, with stratified bootstrap and leave-one-layout-out sensitivity |
| `results/pairs.csv` | The full 54-run main grid, close and lift indices, counts and elapsed seconds |
| `results/phases.csv`, `results/threshold.csv` | Counts through lift and following lift, plus height sensitivity |
| `results/resources.csv` | Request and wait times, action counts and token components |
| `results/tracking.csv` | Tracking error summaries in millimeters |
| results/followup_summary.csv, results/followup_contrasts.csv | Four-arm comparison and seed 26 repeats, including calls on failures |
| results/factorial.csv | Conditional differences on the subset solved by all four arms |
| results/repeat_cells.csv, results/repeat_variation.csv | Same-start trial counts and variation within each model and layout |
| results/repeat_cutoffs.csv | Retrospective completions and common failure penalties for all 35 cutoffs on the new D and E trials |
| results/repeat_phases.csv | New D and E calls through first lift and after it, both for all pairs and jointly solved pairs. A run with no recorded lift stays entirely in the first phase. |
| results/repeat_sensitivity.csv | Descriptive D to E contrasts in the 24 new repeats after omitting one layout, one model and layout combination, or one pair at a time |
| results/followup_episodes.csv | Timing, lift and error diagnostics for the 18 C episodes and 24 new repeats |
| `simulation/` | Original observation, prompt and control logic adapted for optional replay without credentials |

## Study design

A model makes structured decisions at observation boundaries. A local executor interpolates the specified targets and pauses simulator time between decisions. B uses marked fixed and wrist RGB observations and a single absolute target. D allows up to three targets with batching instructions. E adds unlabeled sparse depth measurements to D. The letter order reflects earlier screening. C pairs single targets with depth, G adds interrupt checks to E, and H adds contact-aware instructions to E.

The primary grid includes three variants of placing a black bowl on a plate, three seeds (26 through 28) and two recorded model settings (GPT-6.2 Sol High and GPT-6.3 Astra High). It contains one trial per cell. Initial fingerprints are paired within the nine layout and seed combinations. Development uses seed 23. The single-target depth condition covers the same grid of 18 model and start pairs. Six of these C episodes preceded the follow-up. The follow-up added the other 12 and two more trials of D and E on seed 26 for both models and every layout. The 36-trial repeat analysis includes 12 primary runs. Never add overlapping groups when counting episodes. A separate Goal probe uses seed 29 and a ten-decision limit.

| Primary interface | Stable successes | Decisions | Executed targets | By decision 10 |
| --- | --- | --- | --- | --- |
| B | 18/18 | 267 | 267 | 5/18 |
| D | 18/18 | 181 | 234 | 12/18 |
| E | 18/18 | 152 | 194 | 16/18 |

With one waypoint and sparse depth, C achieved 16/18 using 193 calls. The 24 additional D and E trials produced 11/12 successes each and 144 versus 110 calls. In the new trials, removing the pair with the longest failure shrinks the reduction in calls per success from 23.6% to 1.8%. The two arms failed on different starts. When each unsuccessful episode incurs a common 35-decision penalty, the reduction across all pairs is 7.5%. This retrospective score differs from the 23.6% decrease in observed calls per success.

The primary decision limit was 35. A call means a recorded high-level decision, including terminal declarations. The 10-call column is retrospective. The matched study does not establish equal population success or real-time robustness. Seven original infrastructure records and one interrupted attempt in the follow-up are separate from the completed episodes. See data/followup_usage.csv for the boundary between returned decisions and submitted requests. The data do not reconstruct all backend retries, billing or setup time.

See [DATA.md](DATA.md) for column meanings and [simulation/README.md](simulation/README.md) for implementation details. The original datasets, pretrained model weights, remote access configuration, interactive client and credentials are excluded. Three simulation frames illustrate the studied layouts. The replay scripts depend on the original external simulator packages. The offline analysis and interface tests were checked locally. Two stored trajectories were also replayed in the original Linux simulation environment. See data/replay_audit.csv. The package cannot reproduce a fresh draw from either proprietary model.

## Upstream resources

- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) provides the benchmark.
- [LLM-LIBERO](https://github.com/IRVLUTD/LLM_LIBERO) motivates the structured pose interface.
- [EVA](https://arxiv.org/abs/2612.09399) motivates the comparison with geometry-grounded batching.
- [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) guided the writing and evidence checks.

The interfaces are study-specific adaptations. Upstream software and assets remain subject to their own terms.
