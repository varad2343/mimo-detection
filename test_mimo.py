import numpy as np
import pytest

from mimo import ber, constellation, draw, k_best, ml, mmse, sic, sphere, zf, zf_theory_qpsk


@pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
def test_constellation_is_unit_energy_and_gray(scheme):
    points, labels = constellation(scheme)
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1)
    distance = np.abs(points[:, None] - points[None])
    nearest = distance[distance > 0].min()
    for a, b in zip(*np.where(np.isclose(distance, nearest))):
        assert np.sum(labels[a] != labels[b]) == 1


@pytest.mark.parametrize("detector", [zf, mmse, sic, sphere, k_best, ml])
def test_noiseless_recovery(detector):
    h, y, idx, n0 = draw(np.random.default_rng(0), 200, 3, 3, "qpsk", 90)
    assert np.array_equal(detector(h, y, constellation("qpsk")[0], n0), idx)


@pytest.mark.parametrize("nt,scheme,db", [(2, "qpsk", 5), (4, "qpsk", 3), (3, "16qam", 8), (2, "16qam", 20)])
def test_sphere_decoder_equals_exhaustive_ml(nt, scheme, db):
    h, y, _, n0 = draw(np.random.default_rng(1), 1500, nt, nt, scheme, db)
    points = constellation(scheme)[0]
    assert np.array_equal(sphere(h, y, points, n0), ml(h, y, points, n0))


def test_k_best_with_full_width_is_ml():
    h, y, _, n0 = draw(np.random.default_rng(2), 500, 3, 3, "qpsk", 4)
    points = constellation("qpsk")[0]
    assert np.array_equal(k_best(h, y, points, n0, k=64), ml(h, y, points, n0))


@pytest.mark.parametrize("nt,nr,db", [(4, 4, 10), (2, 4, 4)])
def test_zf_matches_closed_form(nt, nr, db):
    h, y, idx, n0 = draw(np.random.default_rng(3), 200_000, nt, nr, "qpsk", db)
    measured = ber(zf(h, y, constellation("qpsk")[0], n0), idx, "qpsk")
    assert measured == pytest.approx(zf_theory_qpsk(db, nt, nr), rel=0.05)


def test_detector_ranking():
    h, y, idx, n0 = draw(np.random.default_rng(4), 6000, 4, 4, "qpsk", 8)
    points = constellation("qpsk")[0]
    errors = [ber(d(h, y, points, n0), idx, "qpsk") for d in (zf, mmse, sic, ml)]
    assert errors == sorted(errors, reverse=True)
