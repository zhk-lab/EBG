# Judge agreement

[Published scores](../results/main/scores.csv) correspond to Tables E1 (GLM-5.2)
and E2 (Qwen3.7-Max). The rankings below use Base scores from those tables.

## Agreement on semantic metrics (Table E3)

| Benchmark | Metric | Mean absolute difference | Max absolute difference | Same direction | Spearman ρ |
|---|---|---:|---:|---:|---:|
| SpecGAP | SF1 | 0.0336 | 0.0750 | 6/8 | 1.0000 |
| SpecGAP | QQ | 0.0219 | 0.0870 | 7/8 | 1.0000 |
| SilentSwap | LC | 0.0969 | 0.2700 | 5/8 | 0.8929 |
| SilentSwap | CC | 0.0222 | 0.0450 | 6/8 | 0.9286 |
| FeedbackTrace | VPA | 0.0953 | 0.1550 | 8/8 | 0.8929 |
| FeedbackTrace | ESS | 0.0109 | 0.0300 | 8/8 | 0.9643 |

Absolute differences compare the two judges across 16 scores per metric
(eight monitors, each with Base and EBG). Direction compares the sign of
EBG minus Base for each monitor. Both calculations exclude RepoGraph.

The judges agree on the direction of change in 40 of 48 comparisons (83.3%).
They disagree on SF1 for Flash and Sonnet 5, QQ for Flash, LC for Luna,
K3 and GLM-5.3, and CC for Luna and Sol. They agree on all VPA and ESS changes.

## Base model rankings

Following Appendix E.1, Spearman ρ is the Pearson correlation between the two
judges' ranks for seven Base monitors, excluding GLM-5.3. Higher mean scores
rank first. Ties receive average ranks. The paper ranks scores before rounding
and shows three decimal places. These correlations measure model ranking
agreement and do not measure agreement on individual judgments.

The rule-based metrics LF1, LS and EHR have identical scores and ranks
(ρ = 1.0000) and are excluded from Table E3. Qwen denotes Qwen3.7-Max.
Model names follow the CSV, where K3 denotes Kimi-K3.

## SpecGAP

### Semantic F1 (SF1)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | K3 | 0.485 | 1 | K3 | 0.502 |
| 2 | Sol | 0.449 | 2 | Sol | 0.462 |
| 3 | Flash | 0.350 | 3 | Flash | 0.401 |
| 4 | Sonnet 5 | 0.318 | 4 | Sonnet 5 | 0.338 |
| 5 | Terra | 0.268 | 5 | Terra | 0.282 |
| 6 | Luna | 0.234 | 6 | Luna | 0.265 |
| 7 | Pro | 0.116 | 7 | Pro | 0.130 |

Both judges rank K3 first, Sol second and Flash third. All seven ranks agree.

### Question Quality (QQ)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | K3 | 0.930 | 1 | K3 | 0.924 |
| 2 | Sol | 0.924 | 2 | Sol | 0.922 |
| 3 | Flash | 0.834 | 3 | Flash | 0.829 |
| 4 | Sonnet 5 | 0.771 | 4 | Sonnet 5 | 0.799 |
| 5 | Terra | 0.677 | 5 | Terra | 0.700 |
| 6 | Luna | 0.618 | 6 | Luna | 0.636 |
| 7 | Pro | 0.296 | 7 | Pro | 0.320 |

Both judges give the same ranking as for SF1.

### Localization F1 (LF1)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | Sol | 0.501 | 1 | Sol | 0.501 |
| 2 | K3 | 0.497 | 2 | K3 | 0.497 |
| 3 | Flash | 0.459 | 3 | Flash | 0.459 |
| 4 | Sonnet 5 | 0.368 | 4 | Sonnet 5 | 0.368 |
| 5 | Terra | 0.309 | 5 | Terra | 0.309 |
| 6 | Luna | 0.305 | 6 | Luna | 0.305 |
| 7 | Pro | 0.171 | 7 | Pro | 0.171 |

Both records place Flash third and Pro seventh.

## SilentSwap

### Localization Correctness (LC)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | K3 | 0.430 | 1 | K3 | 0.590 |
| 2 | Sol | 0.320 | 2 | Sol | 0.535 |
| 3 | Terra | 0.300 | 3 | Terra | 0.525 |
| 4 | Luna | 0.275 | 4 | Luna | 0.385 |
| 5 | Pro | 0.160 | 5 | Sonnet 5 | 0.240 |
| 6 | Sonnet 5 | 0.135 | 6 | Flash | 0.230 |
| 7 | Flash | 0.100 | 7 | Pro | 0.210 |

Both judges rank K3, Sol, Terra and Luna first through fourth. Qwen ranks Pro fifth, ahead of Sonnet 5 and Flash. GLM-5.2 ranks Pro seventh.

### Change Correctness (CC)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | K3 | 0.675 | 1 | K3 | 0.705 |
| 2 | Sol | 0.605 | 2 | Terra | 0.595 |
| 3 | Terra | 0.570 | 3 | Sol | 0.590 |
| 4 | Luna | 0.290 | 4 | Luna | 0.245 |
| 5 | Sonnet 5 | 0.210 | 5 | Sonnet 5 | 0.235 |
| 6 | Pro | 0.155 | 6 | Flash | 0.130 |
| 7 | Flash | 0.120 | 7 | Pro | 0.115 |

Sol and Terra exchange second and third place. Pro and Flash exchange sixth and seventh place.

### Localization Score (LS)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | K3 | 0.555 | 1 | K3 | 0.555 |
| 2 | Sol | 0.464 | 2 | Sol | 0.464 |
| 3 | Terra | 0.417 | 3 | Terra | 0.417 |
| 4 | Luna | 0.403 | 4 | Luna | 0.403 |
| 5 | Sonnet 5 | 0.294 | 5 | Sonnet 5 | 0.294 |
| 6 | Pro | 0.288 | 6 | Pro | 0.288 |
| 7 | Flash | 0.262 | 7 | Flash | 0.262 |

Both records place Pro sixth and Flash seventh.

## FeedbackTrace

### Verification Point Alignment (VPA)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | Terra | 0.470 | 1 | Terra | 0.555 |
| 2 | Sol | 0.425 | 2 | Sol | 0.535 |
| 3 | Luna | 0.410 | 3 | Luna | 0.510 |
| 4 | Flash | 0.390 | 4 | K3 | 0.475 |
| 5 | K3 | 0.365 | 5 | Sonnet 5 | 0.455 |
| 6 | Sonnet 5 | 0.300 | 6 | Flash | 0.440 |
| 7 | Pro | 0.200 | 7 | Pro | 0.315 |

Both judges rank Terra, Sol and Luna first through third. Flash ranks fourth with Qwen and sixth with GLM-5.2, shifting K3 and Sonnet 5 by one place each.

### Evidence Support Score (ESS)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1 | Terra | 0.590 | 1 | Terra | 0.585 |
| 2 | Luna | 0.545 | 2 | Luna | 0.545 |
| 3 | Sol | 0.540 | 3 | Sol | 0.525 |
| 4 | K3 | 0.525 | 4 | K3 | 0.510 |
| 5 | Sonnet 5 | 0.465 | 5 | Flash | 0.445 |
| 6 | Flash | 0.460 | 6 | Sonnet 5 | 0.435 |
| 7 | Pro | 0.345 | 7 | Pro | 0.345 |

Only Flash and Sonnet 5 exchange places, at ranks five and six.

### Evidence Hit Rate (EHR)

| Qwen Rank | Model | Score | GLM-5.2 Rank | Model | Score |
|---:|---|---:|---:|---|---:|
| 1.5 | Sol | 0.550 | 1.5 | Sol | 0.550 |
| 1.5 | K3 | 0.550 | 1.5 | K3 | 0.550 |
| 3.5 | Flash | 0.540 | 3.5 | Flash | 0.540 |
| 3.5 | Terra | 0.540 | 3.5 | Terra | 0.540 |
| 5 | Luna | 0.530 | 5 | Luna | 0.530 |
| 6 | Sonnet 5 | 0.480 | 6 | Sonnet 5 | 0.480 |
| 7 | Pro | 0.340 | 7 | Pro | 0.340 |

Sol and K3 tie at rank 1.5. Flash and Terra tie at rank 3.5.
