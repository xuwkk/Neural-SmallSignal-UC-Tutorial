# Neural small-signal stability and unit commitment

These tutorials use ANDES to study power-system dynamics and NCET to embed learned stability constraints in optimization models.

## Tutorials

Some tutorials, including the IEEE 14-bus tutorial below, can run directly in Google Colab. Select **Open in Colab** in the tutorial README and run the setup cell to install the dependencies in Colab.

| Tutorial | What you will do |
| --- | --- |
| [01 · IEEE 14-bus small-signal unit commitment](tutorials/01_ieee14_small_signal_uc/README.md) | Generate eigenvalue-labelled operating points, train a neural surrogate, solve a one-period UC, and verify the schedule in ANDES. |

For ELEC70044 - Smart Grid and Data Science students, please directly go to
- [Part V · Data-Driven Stability Assessment](tutorials/01_ieee14_small_signal_uc/part_v_stability_assessment.ipynb) · [Open in Colab](https://colab.research.google.com/github/xuwkk/Neural-SmallSignal-UC-Tutorial/blob/main/tutorials/01_ieee14_small_signal_uc/part_v_stability_assessment.ipynb)

## Local installation

From a terminal, clone the repository and create the shared notebook environment:

```bash
git clone https://github.com/xuwkk/Neural-SmallSignal-UC-Tutorial.git
cd Neural-SmallSignal-UC-Tutorial
mamba env create -f environment.yml
conda activate smallsignal_sco_native
python -m ipykernel install --user --name smallsignal_sco_native --display-name "Python (smallsignal_sco_native)"
```

Open a tutorial notebook in Jupyter or VS Code, select the `Python (smallsignal_sco_native)` kernel, and follow the run order in the tutorial README.
