# Territories and place fields in freely roaming mice

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/williamyixiangzheng/neural-analysis-demo/blob/main/02_territory_and_place_field_mapping/demo.ipynb)

A simulated walk-through of how territories can be measured from position tracking, and how hippocampal activity can be related to them.

**All data in this folder are simulated.** The figures show how the analysis works. They are not results.

## Question

When male mice share a large outdoor enclosure, some of them settle around a resource zone and defend the space around it. Two questions follow:

1. **Behaviour.** How can a territory be defined from tracking data, and where do fights and chases happen relative to its boundary?
2. **Neural activity.** How do hippocampal place fields relate to the territory boundary, and do CA1 and CA2 respond differently to social encounters?

## What the notebook does

The notebook starts from processed data (positions, spike-count matrices, event lists), not from raw recordings.

| Step | Figure |
|---|---|
| Draws the setup and the three kinds of data the analysis starts from | ![setup](figures/fig1_setup.png) |
| Simulates several males over several nights: some settle (residents), some keep roaming (floaters) | ![trajectories](figures/fig2_trajectories.png) |
| Builds occupancy maps and defines each territory as the region that holds 95% of the dwell time; tracks the area used per night | ![territory](figures/fig3_territory.png) |
| Computes the signed distance of each fight and chase to the territory boundary | ![boundary events](figures/fig4_boundary_events.png) |
| Detects sharp-wave ripples in a short LFP snippet (band-pass, envelope, two thresholds) | ![ripples](figures/fig5_lfp_ripples.png) |
| Computes firing-rate maps from a spike-count matrix and labels each cell as inside, at, or outside the boundary | ![place fields](figures/fig6_place_fields.png) |
| Compares spatial information, field area and selectivity between the three groups, with an occupancy control | ![spatial metrics](figures/fig7_spatial_metrics.png) |
| Tests responses to social encounters in CA1 and CA2 with a social modulation index and a time-shift null | ![social responses](figures/fig8_social_responses.png) |

## Files

| File | Contents |
|---|---|
| `demo.ipynb` | The notebook: runs everything and saves the figures |
| `simulate_data.py` | Generative models: tracking across nights, a recording session, an LFP snippet |
| `analysis.py` | Occupancy, territory isopleth, signed distance, rate maps, spatial metrics, social modulation, ripple detection |
| `plotting.py` | Figure helpers; the schematic is drawn in code |
| `figures/` | Output of the notebook |

## Run it

**In the browser:** open the notebook in Google Colab with the badge at the top of this page, then choose Runtime → Run all. The first cell downloads the helper files. Running cells needs a Google account.

**On your computer,** from the repository root:

```bash
conda env create -f environment.yml
conda activate neural-analysis-demo
cd 02_territory_and_place_field_mapping
jupyter lab demo.ipynb
```

To see what happens with no built-in effect, set `boundary_field_scale=1.0` and `boundary_background_scale=1.0`, or `social_fraction={"CA1": 0.0, "CA2": 0.0}`, in the notebook's calls to `simulate_recording_session`.

## Relation to the project

- This demo relates to an ongoing lab project (manuscript in preparation), described on my [project page](https://williamyixiangzheng.github.io/WYZ-Neuro-Portfolio/Project_Fieldwork.html). No data, figures or numbers from the project are included here.
- The code is a simplified re-implementation written for this demo. The enclosure layout, animal counts, thresholds and effect sizes are illustrative choices, not the values used in the project.
- Every effect in the figures is a parameter of the simulation: the settling of residents, events near the boundary, sharper fields at the boundary, and stronger social responses in CA2.
- The simulation is deliberately simple. For example, encounters do not depend on the animal's position here, while in real data they do.

## My role

This is a team project with many contributors. I joined it as an undergraduate researcher and have taken part in each stage: surgeries, collecting recordings, preprocessing, and analysis. Since December 2026 I have been leading the analysis.
