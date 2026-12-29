import numpy as np
import pandas as pd
import torch

import transit

PERIOD, EPOCH, DAYS = 3.3, 1.2, 0.15


def star(second=0.0, even=0.01):
    """Made-up star: slow brightness changes plus a box-shaped dip every 3.3 days."""
    when = np.arange(0, 80, 1 / 48)
    flux = 0.005 * np.sin(when / 4) + np.random.default_rng(0).normal(0, 2e-4, len(when))
    turn = np.round((when - EPOCH) / PERIOD).astype(int) % 2
    dip = np.abs(transit.phase_of(when, PERIOD, EPOCH)) < DAYS / 2
    flux -= np.where(dip, np.where(turn == 0, even, 0.01), 0)
    flux -= np.where(np.abs(transit.phase_of(when, PERIOD, EPOCH + PERIOD / 2)) < DAYS / 2, second, 0)
    return when, transit.flatten(when, flux, PERIOD, EPOCH, DAYS)


def test_flatten_keeps_the_dip():
    when, flux = star()
    inside = np.abs(transit.phase_of(when, PERIOD, EPOCH)) < DAYS / 4
    assert abs(np.median(flux[inside]) + 0.01) < 0.001 and np.std(flux[~inside]) < 0.002


def test_views_show_a_second_star():
    planet = transit.views(*star(), PERIOD, EPOCH, DAYS)[1]
    binary = transit.views(*star(second=0.005, even=0.004), PERIOD, EPOCH, DAYS)[1]
    middle = transit.LOCAL // 2
    assert abs(planet[1, middle] - planet[2, middle]) < 0.1 and abs(planet[3, middle]) < 0.1
    assert binary[1, middle] - binary[2, middle] < -0.3 and binary[3, middle] < -0.3


def test_stars_seen_by_both_telescopes_are_found():
    kepler = pd.DataFrame({"ra": [290.0], "dec": [45.0]})
    tess = pd.DataFrame({"ra": [290.0005, 100.0], "dec": [45.0005, -20.0]})
    assert transit.seen_by_both(tess, kepler).tolist() == [True, False]


def test_network_output_shape():
    assert transit.DipNet().eval()(torch.zeros(3, transit.GLOBAL), torch.zeros(3, 4, transit.LOCAL)).shape == (3,)
