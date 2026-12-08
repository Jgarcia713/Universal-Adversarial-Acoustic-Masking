# Blind listening review

One listener completed 36 randomized A/B comparisons. Each pair used the same one-second carrier excerpt and shared playback gain. The test crossed three carriers (fan, rain, wind), two excerpts per carrier (typical and quiet), two masks (`zero_101` and `random_202`), and three relative gains (0, −0.5, and −1 dB). The listener guessed which clip contained the mask and rated each clip's annoyance from 0 (none) to 4 (very annoying). Scores were matched to the answer key by trial ID.

| Relative gain | Correct identifications | Mean carrier-only annoyance | Mean masked annoyance | Mean paired increase |
| --- | ---: | ---: | ---: | ---: |
| 0 dB | 12/12 | 0.50 | 1.42 | +0.92 |
| −0.5 dB | 11/12 | 0.67 | 1.25 | +0.58 |
| −1 dB | 12/12 | 1.08 | 1.92 | +0.83 |
| All trials | 35/36 | 0.75 | 1.53 | +0.78 |

The listener identified the masked clip in 35 of 36 trials. The mask was rated more annoying in 24 pairs, equally annoying in 11, and less annoying in one. The highest masked-clip rating was 3 out of 4. The mean paired annoyance increases by carrier were +0.83 for fan, +0.58 for rain, and +0.92 for wind.

The smallest observed paired increase was at −0.5 dB. The increase did not decline consistently with attenuation, and carrier-only ratings varied across the gain groups despite reuse of the same excerpts. With one listener, two masks, and repeated excerpts, this is a descriptive listening check. The results show that the tested masks were detectable under these playback conditions. The [classifier gain sweep](notes.md) measured 0, −1, −2, and −3 dB, so effectiveness at −0.5 dB remains unmeasured.

The [trial-level CSV](listening_trials.csv) contains the ratings, answer key, carrier start, phase, and shared playback gain for each pair.
