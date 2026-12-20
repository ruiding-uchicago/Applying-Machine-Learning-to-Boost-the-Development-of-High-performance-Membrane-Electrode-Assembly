# Module IV: online optimization

Code: `optimize.py`. Settings: `config.CASE_PTCO`, `config.SPACES`, `config.BINARY`, `config.OPTIMIZERS`, `config.OPTIMIZERS_QUICK`.

## Idea

A researcher has made a catalyst and measured it in a half cell (composition, particle size, ECSA, mass activity, and so on). The trained mpd model then stands in for experiments: a heuristic optimizer searches the MEA preparation and operating conditions that maximize the predicted maximum power density. New tests can be added to the table, the model refitted, and the loop repeated.

## Procedure (`optimize(pipe, method, space, case, bounds, profile)`)

1. **Objective.** A fitted pipeline from `regression.fit(...)` (CLI `fit`). In the study this is the ANN with `config.TUNED["ANN"]`, trained on all records.
   - Candidates are built in the model's feature order and passed through the fitted pipeline.
   - Features that are neither in the case nor optimized take the training median.
   - The optimizer minimizes −prediction and evaluates the whole population in one batch.
2. **Case** (`case={feature: value}`, CLI `--case`). The default `config.CASE_PTCO` is the study's example (SI Tables S3–S4): a PtCo/C catalyst (95.45/4.54 at.%, 50.9 wt.% metal, 3.5 nm, ECSA 68.1 m² g⁻¹, mass activity 306 mA mg⁻¹), 0.4/0.2 mg_Pt cm⁻², tested in H₂-air at 80 °C.
3. **Space** (`bounds={feature: (lo, hi)}`, CLI `--bounds`; default `config.SPACES[space]`; variables override the case):
   - `small`, 6 variables (SI Table S3): I/C ratio 0.6–1, hot-press temperature 110–140 °C, time 2–5 min, pressure 3–8 MPa, cathode and anode flow 100–2000 mL min⁻¹.
   - `large`, 13 variables (SI Table S4): the six above plus active area 1–25 cm², anode x wt.% Pt/C 20–60, membrane 25–50 µm, humidity 80–100 %, GDE/CCM, cell temperature 70–85 °C and back pressure 0–0.2 MPa.
   - `gde` is rounded to 0/1 before every prediction (`config.BINARY`).
4. **Optimizers** (scikit-opt, SI Table S2). All three use the same population and iteration budget (`full` / `paper`: 100 × 50; `quick`: 40 × 20).
   - `GA`: mutation 0.01, precision 1e-5.
   - `PSO`: w 0.8, c1 = c2 = 0.5.
   - `DE`: F 0.5, mutation 0.01.
5. **Output.** Method, best predicted mpd, wall time, best value of each variable, and the best-so-far history per iteration. `compare(pipe, space, case, bounds)` runs all three (CLI `--method all`).

## Reuse

- The optimum is the next condition to test; its measurement can be appended to the table and the model refitted.
- Optima often sit on the bounds. Widening a bound that is not a physical limit, and counting the training records near the proposed point, shows how much data supports it.
- Any regressor in the zoo can serve as the objective, e.g. `regression.fit("LGBM")`. Comparing the optima of several objectives shows how robust a proposal is.
- Pass your own catalyst as `case`. Any feature left out of the case and the bounds takes the training median.

## Takeaways used downstream

- On the 6-variable task, GA and PSO reached the same maximum, while DE stopped at a lower value and took about twice as long.
- GA and PSO cost about the same time, but PSO needs fewer iterations to reach the maximum, so PSO is the optimizer for larger searches and the default method here.
- On the 13-variable task (membrane thickness and other conditions unlocked), the PSO optimum for the PtCo/C case agrees with the Module II decision rules.
- The surrogate accepts all 27 inputs, so the case values and the optimized variables can be changed for any catalyst and application.
