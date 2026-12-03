# neural-analysis-demo

Small, self-contained demos of neural data analyses from projects I have worked on. Each folder has a notebook that runs end to end on **simulated data** and produces its figures.

By Y. William Zheng ([research portfolio](https://williamyixiangzheng.github.io/WYZ-Neuro-Portfolio/)).

## Demos

| Folder | Topic | Related work | Run online |
|---|---|---|---|
| [01_hippocampal_drift_pv_opto](01_hippocampal_drift_pv_opto/) | Trial-by-trial stability of CA1 place-cell population activity during optogenetic stimulation of PV interneurons, and its link to behaviour | Tang, Chang et al., *Nature Neuroscience* (2026) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/williamyixiangzheng/neural-analysis-demo/blob/main/01_hippocampal_drift_pv_opto/demo.ipynb) |
| [02_territory_and_place_field_mapping](02_territory_and_place_field_mapping/) | Territories from position tracking, and place fields and social responses relative to the territory boundary, in freely roaming mice | Ongoing lab project (manuscript in preparation) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/williamyixiangzheng/neural-analysis-demo/blob/main/02_territory_and_place_field_mapping/demo.ipynb) |

More demos will be added, one folder per project.

## What these demos are

- **Simulated data only.** No recorded data, animal identifiers or unpublished results are included. Effects in the figures are built into the simulations, so the figures illustrate methods, not findings.
- **My own re-implementations.** The code here is written for the demos. Where a paper has released its own analysis code, the demo links to it. Any image reproduced from a published paper is credited where it appears.
- **Team science.** These projects were carried out by many people. Each demo says which part I contributed to.

## Running a demo

**In the browser:** click a demo's "Open in Colab" badge, then choose Runtime → Run all. Running cells needs a Google account.

**On your computer:**

```bash
conda env create -f environment.yml
conda activate neural-analysis-demo
cd 01_hippocampal_drift_pv_opto
jupyter lab demo.ipynb
```

Each notebook uses a fixed random seed, so it reproduces the figures saved in its `figures/` folder.
