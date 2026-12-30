# transit-transfer

![Folded TESS light curve of the planet WASP-121 b](pictures/cover.webp)

Does a planet detector trained on one space telescope still work on another?

When a planet passes in front of its star, the star dims a little. Many other things cause a similar dip, mostly pairs of stars that eclipse each other. NASA's Kepler telescope left thousands of settled cases to learn from. TESS, its successor, watches brighter stars for a much shorter time. This project trains on Kepler, tests on TESS, and measures how many TESS examples it takes before the Kepler knowledge stops being useful.

![AUC against the number of TESS examples, and the typical shape of a dip](results/transfer.png)

## Result

AUC is the chance that a real planet gets a higher score than a false alarm (0.5 is guessing).

| Trained on 5,821 Kepler cases | Kepler stars not used in training (1,423 cases) | TESS (1,982 cases) |
|---|---|---|
| Light curve network | **0.970** | **0.807** |
| Boosted trees on catalogue numbers | 0.946 | 0.798 |

How much do TESS examples help? AUC on TESS stars that were not used in training:

| TESS examples | Network, starting from Kepler | Network, starting from nothing | Boosted trees, TESS only |
|---|---|---|---|
| 0 | **0.807** | | |
| 50 | **0.811** | 0.714 | 0.762 |
| 100 | 0.814 | 0.759 | **0.820** |
| 200 | 0.829 | 0.818 | **0.843** |
| 400 | 0.844 | 0.827 | **0.855** |
| 800 | 0.854 | 0.840 | **0.876** |

What this shows:

- A score of 0.97 on Kepler does not carry over. The same network drops to 0.81 on TESS.
- With 50 TESS examples or fewer, starting from Kepler is clearly the best choice. It is worth about 0.10 in AUC against a network that starts from nothing.
- More TESS data recovers only part of the loss. Even with 800 examples the best score is 0.876, far from 0.97.
- From 100 examples on, simple boosted trees trained only on TESS are ahead of the network. The Kepler start still helps the network at every size, but it is no longer the best tool.
- The right side of the figure shows what separates the two groups. Planets give a flat-bottomed dip, false alarms a more V-shaped one. The dotted lines (difference between odd and even dips) are higher for false alarms across the whole window, not only in the dip, so most of that difference is noise in the light curves and not a sign of two stars.

## TESS cases that are still open

`python transit.py --candidates` tunes the network on all settled TESS cases and ranks the open ones. 2,349 of 5,200 had light curves in the archive. The top 200 are in `results/candidates_top.csv`. The score is a ranking to help decide what to look at first. It is not a probability, and nothing in the list is a discovery.

## How it works

- Each case is a repeating dip in the light of a star. The light curve is flattened, folded on the period and turned into five short pictures: the whole orbit, a close-up of the dip, the odd dips, the even dips, and the point half an orbit later. Odd and even dips of different depth, or a second dip half an orbit later, point to two stars and not a planet.
- **Light curve network**: a small 1D convolutional network on those pictures, in the style of AstroNet (Shallue and Vanderburg, 2018). The score is the average of 5 networks.
- **Boosted trees**: 8 numbers from the catalogue and the light curve, such as period, depth, duration and star size. No pictures.
- Stars that were seen by both telescopes are removed from the TESS test, because their answer is already in the training data. All dips of one star stay on the same side of every split.
- The Kepler columns that contain the vetting result (`koi_score`, `koi_pdisposition`, `koi_fpflag_*`) are not used.

## Data

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/): Kepler and TESS cases that astronomers have settled as planet or false alarm
- [MAST](https://archive.stsci.edu/) public light curves of both missions, read from its open copy on AWS

## Run it

```
pip install -r requirements.txt
pytest
python transit.py
```

It downloads several thousand light curves. Add `--candidates` to rank the TESS cases that are still open.
The full run with `--candidates` took 39 minutes on a 4 core CPU, most of it downloading.

## Limits

- 767 of the 2,749 settled TESS cases had no 2-minute light curve in the archive and are left out. Stars with 2-minute data were picked by astronomers, so they are not a random sample.
- TESS planets that are settled lean towards large planets on short orbits, because those are the easiest to confirm. The scores may not hold for small planets.
- The share of planets differs between the two sets (36% in Kepler, 61% in TESS). AUC does not depend on that share, but any fixed cut-off would have to be set again for TESS.
- Period and dip time come from the catalogue. The project judges dips that someone already found. It does not search for new ones.
