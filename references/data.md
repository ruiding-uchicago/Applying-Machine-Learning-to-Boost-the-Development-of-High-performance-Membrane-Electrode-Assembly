# Data

One table, `data/mea_records.csv` (918 rows × 156 columns, UTF-8). Each row is one PEMFC single-cell test of a Pt-based cathode catalyst reported in one of 293 articles (2003–2020). Load it with `mea_boost.data.load()`, which renames every column to the canonical names below. An empty cell means the value was not reported.

To work on your own table, give it the same columns (CSV headers or canonical names) and pass it as `data.load("my.csv")`, as `df=` to any entry point, or as `--data my.csv` on any CLI command. Only the columns a command uses need to be present.

Columns marked **feature** are the 66 candidate features (`config.CANDIDATE_FEATURES`, SI Table S1). The 27 kept after screening (`config.SELECTED_FEATURES`) are the inputs of Modules II–IV. Columns marked *ref* are kept for reference; not a model feature.

## Provenance (ref)

| CSV column | canonical | meaning |
|---|---|---|
| Title | `title` | title of the source article |
| Corresponding Author | `corresponding_author` | corresponding author |
| Country, Institute | `country`, `institute` | affiliation of the source study |
| Year | `year` | publication year (used by the Pt-usage views) |
| Sample Name | `sample` | catalyst label in the source article (may be empty) |

## Catalyst composition (feature)

| CSV column | canonical | meaning / unit |
|---|---|---|
| Pt, Pd, Au, Ir, Ru, Ni, Co, Fe, Mn, Zn, Cu, Ti, Cr, Mo, Ag, V, Sc, W, Os, Ga at% in Metal Element | `pt_at_metal` … `ga_at_metal` | at.% of the element among the metal atoms of the nanoparticles |
| Total Metal Mass Ratio (wt%) | `metal_wt` | total metal mass fraction of the catalyst |
| N, Sn, S, O, Ti, Ta, Nb, Si, W at% in Catalyst | `n_at_mix` … `w_at_mix` | at.% in the whole catalyst (metal + carbon/oxide support): heteroatom doping and oxide supports |
| Carbon Support Mass Ratio (wt%) | `carbon_wt` | carbon support mass fraction |

## Catalyst structure

| CSV column | canonical | role | meaning / unit |
|---|---|---|---|
| Particle Diameter (nm) | `particle_nm` | feature | average particle size |
| Particle Size Variance | `particle_var` | ref | reported spread of the particle size (nm) |
| Carbon Support Type | `support_type` | ref | support name, e.g. XC-72R, CNTs, graphene (text) |
| Carbon Support Particle Diameter (nm) | `support_particle_nm` | ref | support particle size |
| Support BET Surface Area (m2/g) | `support_bet` | feature | BET area of the support |
| Special Structure | `structure` | ref | nanostructure name, e.g. core-shell, nanowire (text) |
| Nanostructure Particle / Nanowire / Core-Shell (0/1) | `nano_particle`, `nano_wire`, `nano_core_shell` | feature | nanostructure flags |

## Catalyst synthesis

| CSV column | canonical | role | meaning / unit |
|---|---|---|---|
| Wet Reduction Temperature (degC), Time (min), pH | `wet_red_T`, `wet_red_time`, `wet_red_ph` | feature | wet-chemical reduction |
| Microwave (0/1) | `microwave` | feature | microwave-assisted reduction |
| Reducing Agent | `reductant` | ref | reductant name, e.g. ethylene glycol, NaBH4 (text) |
| Reductant Polyol / Organic / Inorganic (0/1) | `red_polyol`, `red_organic`, `red_inorganic` | feature | reductant class: polyols; other organics such as oleylamine; inorganics such as NaBH₄ |
| Annealing Reduction (0/1) | `anneal_reduction` | feature | precursor reduced directly by annealing |
| Annealing Temperature (degC), Time (h) | `anneal_T`, `anneal_time_h` | feature | 25 °C = not annealed |
| Annealing Atmosphere H2 / Inert (0/1) | `anneal_reductive`, `anneal_inert` | feature | annealing atmosphere |

## Half-cell (RDE) results

| CSV column | canonical | role | meaning / unit |
|---|---|---|---|
| ECSA (m2/g) | `ecsa` | feature | electrochemically active surface area |
| Mass Activity (mA mg-1) | `mass_activity` | feature | ORR mass activity at 0.9 V |
| Specific Activity (mA cm-2) | `specific_activity` | ref | ORR specific activity |
| Half-Wave Potential, Onset Potential (V vs RHE) | `half_wave_V`, `onset_V` | ref | ORR polarization |
| ADT Cycles | `adt_cycles` | ref | cycles of the accelerated durability test |
| Half-Wave Potential Loss (mV), Mass Activity Loss (mA mg-1), Specific Activity Loss (mA cm-2) after ADT | `adt_half_wave_loss_mV`, `adt_ma_loss`, `adt_sa_loss` | ref | losses after the ADT |

## MEA preparation and cell operation

| CSV column | canonical | role | meaning / unit |
|---|---|---|---|
| I/C Ratio (Ionomer/Catalyst) | `ic_ratio` | feature | ionomer / catalyst mass ratio in the ink |
| Active Area (cm2) | `active_area` | feature | MEA active area |
| Cathode Pt Loading, Anode Pt Loading (mgPt cm-2) | `cathode_pt_loading`, `anode_pt_loading` | feature | Pt loading |
| Anode Catalyst x wt% Pt/C | `anode_pt_wt` | feature | x in "x wt.% Pt/C" at the anode |
| Membrane | `membrane` | ref | membrane name, e.g. nafion 212 (text) |
| Membrane Thickness (um) | `membrane_um` | feature | membrane thickness (µm) |
| Hot Press Temperature (degC), Time (min), Pressure (MPa) | `hp_T`, `hp_time`, `hp_pressure` | feature | hot pressing |
| Humidity (%) | `humidity` | feature | relative humidity of the feed gases |
| GDE for 1 / CCM for 0 | `gde` | feature | 1 = gas diffusion electrode, 0 = catalyst-coated membrane |
| Cell Temperature (degC) | `cell_T` | feature | cell temperature |
| Anode Gas (H2), Cathode Gas (O2/air) Flow Rate (ml min-1) | `anode_flow`, `cathode_flow` | feature | reported flow rates |
| Anode, Cathode Stoichiometry | `anode_stoich`, `cathode_stoich` | ref | reported stoichiometric ratios |
| Anode, Cathode Flow from Stoichiometry (ml min-1) | `anode_flow_stoich`, `cathode_flow_stoich` | ref | flow rates including values converted from stoichiometry |
| Back Pressure (MPa) | `back_pressure` | feature | back pressure |
| Current Decay at 0.6 V (mA cm-2) | `current_decay_0p6V` | ref | current loss at 0.6 V in a cell durability test |
| Cathode Gas Oxygen Ratio | `o2_fraction` | feature | O₂ fraction of the cathode gas: 0.21 = air, 1 = oxygen |

## Performance (targets)

| CSV column | canonical | role | meaning / unit |
|---|---|---|---|
| Maximum Power Density (mW cm-2) | `mpd` | target | maximum power density reported in the article |
| Maximum Power Density on Curve Grid (mW cm-2) | `mpd_grid` | ref | maximum of j × V over the stored curve |
| Qualified (0/1) | `qualified` | ref | stored label; equals `data.qualified(df)` |
| Open Circuit Voltage (V) | `ocv` | curve target | open-circuit voltage |
| Voltage at 100 … 3000 mA cm-2 (V) | `v_100` … `v_3000` | curve target | cell voltage at each current density |
| Power Density at 100 … 3000 mA cm-2 (mW cm-2) | `p_100` … `p_3000` | ref | j × V at each current density |
| Maximum of Grid Power Density (mW cm-2) | `p_grid_max` | ref | maximum of `p_100` … `p_3000` |

- Past the last reported current, a curve is stored as 0.01 V (`config.CURVE_FLOOR_V`). Curve scores use only points above this value. Curve models learn the whole vector, so they also learn where the curve ends.
- `data.curve_power(V)` gives j × V for any voltage vector.

## Pt-usage view (ref; 862 records, empty elsewhere)

| CSV column | canonical | meaning / unit |
|---|---|---|
| Pt Use (g kW-1) | `pt_g_per_kw` | cathode Pt per kW at maximum power = `cathode_pt_loading` / `mpd` × 1000 |

## Derived labels

- `data.qualified(df, standard)` returns 1 if `mpd` reaches the gas-specific threshold.
  - `doe` (default, `config.QUALIFIED`): 1000 mW cm⁻² in H₂-air, which is the DOE 2020 target. In H₂-O₂ the threshold is 1250 mW cm⁻².
  - `low`, `high` and `ultrahigh` (`config.APRIORI_STANDARDS`) are the (air, oxygen) pairs (750, 1000), (1000, 1250) and (1250, 1500). They are used for association rules.
- `data.gas(df)` returns `air` or `oxygen`.
- With the default rule, 106 of 918 records are qualified.

## Missing values

Missing feature values are filled with training medians inside every model pipeline. For new rows, a feature left empty also takes the training median. Pipeline details: `prediction.md`.

## Descriptive views

| call | CLI | output |
|---|---|---|
| `explore.correlation(features, method)` | `corr --features selected --method spearman` | pairwise Spearman, Pearson or Kendall correlation on reported values |
| `explore.pt_usage()` | `pt-usage` | per record: year, cathode gas, cathode Pt loading, mass activity, `mpd` and Pt use (g kW⁻¹) |
| `explore.pt_usage_by_year()` | `pt-usage --by-year` | per year and cathode gas: median and count of loading, `mpd` and Pt use, in flat columns such as `mpd_median` and `pt_g_per_kw_count` |
