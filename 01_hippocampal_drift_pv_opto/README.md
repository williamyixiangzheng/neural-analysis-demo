# Representational drift and CA1 PV interneurons

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/williamyixiangzheng/neural-analysis-demo/blob/main/01_hippocampal_drift_pv_opto/demo.ipynb)

A simulated walk-through of two analyses from Figure 7 of

> Tang, W.\*, Chang, H.\*, Liu, C., Perez-Hernandez, S., Zheng, W. Y., Park, J., Karaba, L. A., Oliva, A., & Fernandez-Ruiz, A. (2026). Circuit mechanisms for disentangled representations and generalization in the hippocampus. *Nature Neuroscience*. https://doi.org/10.1038/s41593-026-02491-x

**All data in this folder are simulated.** The data figures show how the analysis works. They are not results from the paper. The only images taken from the paper are the two schematics (Fig. 7e and the maze schematic of Fig. 7k); see "Figure credit" below.

## Question

Hippocampal place cells change their activity slowly over time, even in an unchanged environment ("representational drift"). The paper proposes that local inhibition by parvalbumin (PV) interneurons in CA1 shapes this drift. Two experiments test the idea:

1. **Linear track.** Does disrupting the spike timing of PV interneurons with light make place-cell population activity more stable from trial to trial?
2. **Memory task.** Does the same stimulation change accuracy in a delayed spatial alternation task?

## What the notebook does

| Step | Figure |
|---|---|
| Shows the block design from the paper (Fig. 7e): PRE (no light), PV-STIM (light while running), POST (no light) | ![design](figures/fig1_design.png) |
| Simulates CA1 place cells whose fields drift across trials, with a smaller drift step during PV-STIM, and plots one cell trial by trial | ![example cell](figures/fig2_example_cell.png) |
| Computes the population-vector correlation between every pair of trials, for both running directions | ![PV correlation matrix](figures/fig3_pv_correlation_matrix.png) |
| Summarises within-block correlation per session and compares blocks with a paired test | ![block summary](figures/fig4_block_summary.png) |
| Shows the maze schematic from the paper (Fig. 7k), simulates alternation sessions with stimulation in random blocks, for PV::ChR2 and wild-type mice, and tests the change in accuracy | ![behaviour](figures/fig5_behaviour.png) |

## Files

| File | Contents |
|---|---|
| `demo.ipynb` | The notebook: runs everything and saves the figures |
| `simulate_data.py` | Generative models for both simulated datasets |
| `analysis.py` | Place-cell selection, population-vector correlation, performance difference |
| `plotting.py` | Figure helpers |
| `assets/` | `paper_fig7e.png` and `paper_fig7k_schematic.png`, the two schematics reproduced from the paper |
| `figures/` | Output of the notebook |

## Run it

**In the browser:** open the notebook in Google Colab with the badge at the top of this page, then choose Runtime → Run all. The first cell downloads the helper files. Running cells needs a Google account.

**On your computer:** from the repository root:

```bash
conda env create -f environment.yml
conda activate neural-analysis-demo
cd 01_hippocampal_drift_pv_opto
jupyter lab demo.ipynb
```

To see what happens with no effect of stimulation, set `stim_drift_scale_range=(1.0, 1.0)` or `stim_logit_shift=0` in the notebook's calls to the simulation functions.

## Relation to the paper

- The authors' original MATLAB code is in [drift_project](https://github.com/williamyixiangzheng/drift_project). This demo is a separate Python re-implementation of the population-vector analysis and shares no code or data with it.
- The session summary here uses one value per simulated session, which is simpler than the paper's statistics.
- The simulation here is a simple descriptive model (drifting place fields with Poisson spiking). It is not the circuit model used in the paper.
- For the real data, statistics and conclusions, see the paper.
- **Figure credit.** The two images in `assets/` are reproduced from Fig. 7e and Fig. 7k (schematic only) of the paper, and they also appear in `figures/fig1_design.png` and `figures/fig5_behaviour.png`. © The Author(s), under exclusive licence to Springer Nature America, Inc. 2026. The mouse illustration in Fig. 7e was adapted by the authors from SciDraw under CC BY 4.0. These images are not my work and are not covered by any licence that applies to the rest of this repository.

## My role

I am one of several co-authors. My part of the project was experimental: programming the behavioural task control, training mice, and running the PV-interneuron optogenetic experiments. I also contributed to spike sorting, video tracking and population analysis. The population-coding model and the published analysis code were developed by the first authors.
