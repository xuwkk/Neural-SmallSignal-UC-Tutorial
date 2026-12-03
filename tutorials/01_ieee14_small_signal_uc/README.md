# Tutorial 01 · IEEE 14-bus small-signal stability-constrained unit commitment

This tutorial presents an end-to-end workflow for learning and embedding a
small-signal stability constraint in a one-period unit commitment problem.
Using a compact IEEE 14-bus example, it generates eigenvalue-labelled operating
points with ANDES, trains a small residual ReLU regressor in PyTorch, converts the
trained model into exact MILP constraints with NCET, and compares baseline and
stability-constrained decisions in CVXPY. The implementation is intentionally
small and readable so that each modelling step can be followed alongside the
code.

## Key packages

| Package | Purpose |
| --- | --- |
| [ANDES](https://docs.andes.app/) | Run AC power flow, dynamic initialization, and small-signal eigenvalue analysis. |
| [PyTorch](https://pytorch.org/) | Train the residual ReLU network to predict the critical eigenvalue real part. |
| [CVXPY](https://www.cvxpy.org/) | Formulate and solve the baseline and stability-constrained unit commitment problems. |
| [NCET](https://github.com/xuwkk/ncet) | Encode the trained PyTorch network as mixed-integer linear constraints in CVXPY. |

For the unit commitment tutorial, run the two notebooks in order.

1. [Inspect the ANDES case and evaluate one operating point](small_signal_concept_with_andes.ipynb). [Open in Colab](https://colab.research.google.com/github/xuwkk/Neural-SmallSignal-UC-Tutorial/blob/main/tutorials/01_ieee14_small_signal_uc/small_signal_concept_with_andes.ipynb)
2. [Train the surrogate, solve the UC and verify both schedules](stability_constrained_optimization_with_ncet.ipynb). [Open in Colab](https://colab.research.google.com/github/xuwkk/Neural-SmallSignal-UC-Tutorial/blob/main/tutorials/01_ieee14_small_signal_uc/stability_constrained_optimization_with_ncet.ipynb)

## Smart Grid and Data Science course lab

This standalone lab uses the same IEEE 14-bus system. It is designed for ELEC70044 - Smart Grid and Data Science at Imperial College. 

Students generate training data with ANDES, train a neural network to predict the real part of the critical eigenvalue, and test it on fresh operating points. They then vary solar output near the stability boundary to check when the network predicts stability for a point that ANDES flags as unstable. A final experiment changes the reactance of line 7–8 while holding all eight network inputs fixed. [Part V · Data-Driven Stability Assessment](part_v_stability_assessment.ipynb) · [Open in Colab](https://colab.research.google.com/github/xuwkk/Neural-SmallSignal-UC-Tutorial/blob/main/tutorials/01_ieee14_small_signal_uc/part_v_stability_assessment.ipynb)

## Running the notebooks

Follow the [shared installation instructions](../../README.md#local-installation), then run the notebooks with this tutorial folder as the working directory.

In Colab, run the setup cell near the top of each notebook to fetch the tutorial files and install its dependencies.

The tutorial's [outputs](outputs/) include the example dataset and trained regressor. Download any new Colab outputs you want to keep before ending the session.

The simulations load `ieee14/ieee14_regcp1.xlsx` from the installed ANDES package. A [reference copy of the workbook](learning_material/ieee14_regcp1_copy.xlsx) is included for inspection.

## Further Reading

The tutorial has been presented at the 3rd International Summer School on IBR-dominated power systems, which was held in Glasgow on Sept. 2026, together with [Dr. Fei Teng](https://profiles.imperial.ac.uk/f.teng).

For the complete model design and implementation notes of the tutorial, see [tutorial_design_and_instructions.md](learning_material/tutorial_design_and_instructions.md).

Link to the NCET documentation: [NCET](https://github.com/xuwkk/ncet).

For references on related topics, see

[1] W. Xu, Z. Chu and F. Teng, "Learning-Augmented Power System Operations: A Unified Optimization View," in IEEE Transactions on Power Systems, doi: 10.1109/TPWRS.2026.3726363.

[2] W. Xu, H. Jia, Y. Wang, N. Zhang and F. Teng, "Input Convex Neural Network as a Surrogate in Stability-Constrained Optimization for IBR-Dominated Power Systems," in IEEE Transactions on Power Systems, vol. 41, no. 5, pp. 4037-4040, Sept. 2026, doi: 10.1109/TPWRS.2026.3709567.
