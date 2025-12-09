# SQD_battery_reactions

Repo for scripts used in paper [Scaling active spaces in simulations of surface reactions through sample-based quantum diagonalization](https://arxiv.org/abs/2503.10923).

Note that output of scripts are omitted, but should be reproducible from XYZ files for both reactant and product. We abstain from providing outputs for each step, but they produce the output for the next one starting form the XYZ files. Workflow is detailed in the workflow folder and below.

1) DFT calculations before Pipek Mezey localization. Must be done for Product and Reactant. Start from the XYZ files.
2) DFT calculations after Pipek Mezey localization. Must be done for Product and Reactant. Start from the XYZ files.
3) DFT calculations for ad_atoms. Start from the XYZ files.
4) DFT calculations for Lithium slabe. Must be done for Product and Reactant. Start from the XYZ files.
5) Generate .cub files for all molecular orbitals. Will require the DFT results.
6) Calculate the Electronic density difference according to the paper. Will require the DFT results
7) Get orbital overlaps. Will require the density difference.
9) Sort orbitals according to threshold. Will require the overlaps
10) CCSD Calculations on inital Active Space to assemble pairwise and Natural orbitals Active Spaces. Requires orbital list for the Active Space.
11) CCSD calculations to verify the newly created Active Spaces. Requires NO and pairwise Active Spaces.
12) HF Transform so electronic integrals can be passed to Qiskit/ffsim if so desired.
13) Building and sampling truncated LUCJ circuit from CCSD. Can be done on quantum hardware, via MPS on truncated circuits or even with GPU acceleration.
14) SQD on classical hardware using the DICE solver. Must use a dict count from any of the above sampling methods.
15) Ext-SQD on classical hardware using DICE solver. Use saved results form SQD calculations (SQD file size can start to creep into TB range for large orbital counts)
16) HCI on classical compute. Only requires the electronic integrals and Active Space.
17) Ext-HCI on classical compute. works on previous HCI result file

There are some extra scripts and data provided as well. 

* The classical compute calculations were deployed on Ray clusters, so the code for starting them up is provided.
* SQD and Ext-SQD can be run from individual scripts for each orbital count or as a single script for multiple runs. Both scripts are provided.
* We provide our pt2_solver. It couples seamlessly with DICE and the qiskit addon for anyone that wishes to run PT2 as well. Simpli replace the dice_solver.py
* There are master versions of both `utils_classical_twist.py` and `subroutines_twist.py`. If a setp requires a modified version then it is provided inside its folder.
* Energy values and the notebook used to plot the data in the paper are also provided.

Code is provided as is. Documentation is lacking but scripts are heavily commented. Some scripts feature modfications from original Qiskit and qiskit add-on code already publicly available. Whenever that is the case there is a disclaimer at the top of the script.

Contributions and PRs will not be accepted. Users are welcome to fork and modify it as they please in accordance to the License.
