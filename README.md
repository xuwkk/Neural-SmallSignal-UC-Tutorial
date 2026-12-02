# Neural small-signal stability and unit commitment

These tutorials use ANDES to study power-system dynamics and NCET to embed learned stability constraints in optimization models.

## Tutorials

| Tutorial | What you will do |
| --- | --- |
| [01 · IEEE 14-bus small-signal unit commitment](tutorials/01_ieee14_small_signal_uc/README.md) | Generate eigenvalue-labelled operating points, train a neural surrogate, solve a one-period UC, and verify the schedule in ANDES. |

## Local installation

From a terminal, clone the repository and create the shared notebook environment:

```bash
git clone https://github.com/xuwkk/Neural-SmallSignal-UC-Tutorial.git
cd Neural-SmallSignal-UC-Tutorial
mamba env create -f environment.yml
conda activate smallsignal_sco_native
python -m ipykernel install --user --name smallsignal_sco_native --display-name "Python (smallsignal_sco_native)"
```

Open a tutorial notebook in Jupyter or VS Code and select the `Python (smallsignal_sco_native)` kernel. Each tutorial README lists the run order and Colab links.
