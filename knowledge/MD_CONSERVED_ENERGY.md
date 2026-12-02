# Conserved energy in molecular dynamics

**Knowledge note | 2026-12-02**

## 1. Physical meaning

In an isolated NVE system with a time-independent Hamiltonian, the physical total energy is kinetic plus potential energy. Exact Hamiltonian dynamics conserves this quantity; numerical integration introduces errors.

In NVT and NPT simulations, physical total energy can fluctuate because the thermostat and barostat exchange energy with the system. GROMACS reports a separate conserved-energy quantity (CE), whose definition depends on the coupling algorithms. For stochastic algorithms, the associated effective-energy diagnostic accounts for coupling contributions. It is not simply the physical total energy or enthalpy.

V-rescale and C-rescale are legitimate equilibrium-sampling algorithms for temperature and pressure control, respectively. Their use does not imply that arbitrary CE drift is harmless.

## 2. Interpreting drift

Absolute drift alone is an inadequate quality criterion. Report the fitted slope, system size, time interval, ensemble, coupling algorithms, timestep, constraints, precision, and nonbonded settings.

For a fitted slope m in kJ mol⁻¹ ns⁻¹ and N atoms:

- Normalized drift per atom per ns = m / N.
- Normalized drift per atom per ps = m / (1000 N).

Retain the sign as well as the magnitude. Normalization helps comparisons but does not make different systems or algorithms strictly equivalent.

There is no universal CE acceptance threshold. Constraints, finite integration timestep, force approximations and neighbor-list buffering can contribute to drift. Different contributions may cancel; therefore small net drift is not sufficient proof of accurate dynamics. Conversely, nonzero drift alone is not proof of incorrect equilibrium sampling.

The GROMACS Verlet buffer tolerance estimates a specific contribution from pair-list truncation, not a universal acceptance limit for measured total CE drift. Runtime adjustment of nstlist and rlist can be normal automatic optimization; inspect the actual log.

## 3. Practical quality-control workflow

1. Extract Conserved En., Potential, Total Energy, Temperature, Pressure, Density and Volume from the EDR using gmx energy, as available for the ensemble.
2. Verify energy labels, units, time grid, finite values and segment provenance. Inspect plots, fit slopes over explicitly stated intervals, and separate equilibration transients from production.
3. Normalize CE drift by atom count and time units. Compare like-for-like configurations and relevant published benchmarks; do not treat a forum example as a universal threshold.
4. Review runtime settings, constraint warnings, neighbor-list parameters, thermostat/barostat parameters and software version. Distinguish raw input MDP from effective parameters.
5. Assess temperature and pressure with block averages and autocorrelation-aware uncertainty, and density, volume and potential energy for systematic trends. Large instantaneous pressure fluctuations are not automatically failures.
6. Evaluate structural stability, replicate agreement, sampling convergence and the observables relevant to the scientific question. RMSD alone does not establish convergence.
7. If CE drift remains unexplained or scientifically consequential, consider controlled timestep, constraint or precision sensitivity tests. Do not restart production solely because the absolute CE slope looks large.

## 4. Decision principle

Use CE as a numerical diagnostic within a broader validation framework, not a standalone pass/fail test. A preliminary thermodynamic screen is not proof of structural convergence, correct ensemble sampling or scientific validity. For segmented simulations, examine each segment and document restart boundaries; do not blindly compare CE offsets across newly initialized runs.

## 5. References

1. Bussi, G., Donadio, D., and Parrinello, M. (2007). Canonical sampling through velocity rescaling. *Journal of Chemical Physics*, 126, 014101. https://doi.org/10.1063/1.2408420
2. Bernetti, M., and Bussi, G. (2020). Pressure control using stochastic cell rescaling. *Journal of Chemical Physics*, 153, 114107. https://doi.org/10.1063/5.0020514
3. Del Tatto, V., Raiteri, P., Bernetti, M., and Bussi, G. (2022). Molecular dynamics of solids at constant pressure and stress using anisotropic stochastic cell rescaling. *Applied Sciences*, 12, 1139. https://doi.org/10.3390/app12031139
4. GROMACS 2022 Reference Manual. Molecular dynamics algorithms, including energy drift and pair-list buffering. https://manual.gromacs.org/documentation/2022/reference-manual/algorithms/molecular-dynamics.html
5. GROMACS documentation. gmx energy: energy statistics and drift. https://manual.gromacs.org/2024.0/onlinehelp/gmx-energy.html
6. GROMACS developer forum discussion (practical guidance, not peer-reviewed acceptance criteria): https://gromacs.bioexcel.eu/t/huge-conserved-energy-drifts-cg-simulation/8053

This reusable note contains no unpublished project-specific measurements.
