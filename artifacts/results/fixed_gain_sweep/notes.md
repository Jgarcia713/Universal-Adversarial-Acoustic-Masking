# Fixed-gain masking sweep

Four bank candidates represent matched seeds 101 and 202 with zero and random initialization. The saved scratch residual was evaluated at the same four gains. This development run used the original frozen CNN, 488 keystrokes, and four repeats per carrier. Attenuation is relative to the historical transfer setting for each carrier. The 0 dB effective residual multipliers are 0.675 for fan and 0.90 for rain and wind.

The pairing check confirmed identical carrier starts, residual phases, and labels across all 22 conditions within each trial. Every 0 dB mask condition and the carrier-only control reproduced its saved transfer correct-count for each corresponding repeat.

## Effect of turning the masks down

Mean increase in classifier accuracy versus the same mask at 0 dB, in percentage points. The means cover the four bank candidates.

| Attenuation | Fan | Rain | Wind |
| --- | ---: | ---: | ---: |
| −1 dB | +1.97 | +1.60 | +2.63 |
| −2 dB | +3.71 | +3.02 | +4.97 |
| −3 dB | +5.20 | +4.10 | +6.90 |

For qualification, the comparison is against the **saved scratch residual at 0 dB** on each carrier. The number passing the two-point limit on all three carriers was **4/4 at 0 dB, 2/4 at −1 dB, and 0/4 at both −2 and −3 dB**. At −1 dB, both failures came from fan. The largest increase relative to scratch at that setting was 2.25 points for fan, 1.95 for rain, and 1.79 for wind. Wind lost the most effectiveness relative to its own 0 dB setting, but these four bank masks started ahead of scratch on wind in these repeats.

These results bracket the playback tradeoff on four candidates. They use repeated measurements of the same development keystrokes and one classifier. Listening observations and full-bank qualification at the eventual playback gains are pending.

## Reproduce

```sh
python -m acoustic_masking evaluate --config configs/fixed_gain_sweep.yaml
```

[Per-mask accuracy and deltas](accuracy_by_gain.csv) · [Run configuration, hashes, and environment](manifest.json) · [Listening notebook](../../../notebooks/mask_listening_test.ipynb)
