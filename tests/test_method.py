"""Properties of the method that must hold for any data. Run with: pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.config import (LOCAL_VAR, PLANE_VAR, RESIDUAL_STD, SCALE_VAR, TIME_SCALE)  # noqa: E402
from csep.episodes import Episodes, cut_runs  # noqa: E402
from csep.evidence import bearing_kernel, replay  # noqa: E402
from csep.range_field import inverse_range_bins, range_field  # noqa: E402
from csep.receivers import TREES, Session, network_inputs  # noqa: E402
from csep.risk import calibrate, count  # noqa: E402
from csep.synthetic import make_episodes  # noqa: E402

CASES = ("unsent", "blind", "both")
M = 4                                                                            # sectors per packet


@pytest.fixture(scope="module")
def episodes():
    return make_episodes(episodes=3, seed=7)


def with_ranges(e, range_m):
    return Episodes(e.dataset, range_m, e.log_range, e.free_logit, e.site)


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def received(e, case):
    """(n, T, S) which sectors arrive, from the claims that they settle"""
    missing = replay(e, case, M).missing
    return ~missing[..., 1] if case != "blind" else np.ones(missing.shape[:3], bool)


def everything(session):
    return (session.replayed.features, session.replayed.held_bins, session.fields["full"], session.base_inputs())


# --- What the receiver may know ---------------------------------------------------------------------------------------

def test_unsent_sonar_is_never_used(episodes):
    """Changing every range that was not sent changes nothing."""
    arrived = received(episodes, "unsent")
    changed = np.where(arrived, episodes.range_m, np.random.default_rng(0).uniform(0.5, 9, arrived.shape))
    a = Session(episodes, "unsent", M)
    b = Session(with_ranges(episodes, changed.astype(np.float32)), "unsent", M)
    assert all(same(x, y) for x, y in zip(everything(a), everything(b)))
    assert not same(a.episodes.events, b.episodes.events)


@pytest.mark.parametrize("case", ("blind", "both"))
def test_hidden_obstacles_look_like_empty_sectors(episodes, case):
    """An obstacle inside the blind zone and no return at all give the same evidence."""
    near = np.exp(episodes.log_d[0])
    hidden = episodes.range_m < near
    assert hidden.any()
    a = Session(episodes, case, M)
    b = Session(with_ranges(episodes, np.where(hidden, np.inf, episodes.range_m).astype(np.float32)), case, M)
    assert all(same(x, y) for x, y in zip(everything(a), everything(b)))
    assert same(a.missing, b.missing)


@pytest.mark.parametrize("case", CASES)
def test_nothing_from_the_future(episodes, case):
    """The evidence at frame t does not change when all later data change."""
    t, other = 60, make_episodes(episodes=3, seed=8)

    def splice(a, b):
        return np.concatenate([a[:, :t], b[:, t:]], 1)
    spliced = Episodes(episodes.dataset, *(splice(getattr(episodes, f), getattr(other, f))
                                          for f in ("range_m", "log_range", "free_logit")), episodes.site)
    a, b = Session(episodes, case, M), Session(spliced, case, M)
    assert all(same(x[:, :t], y[:, :t]) for x, y in zip(everything(a), everything(b)))
    assert not same(everything(a)[0][:, t:], everything(b)[0][:, t:])


def test_lost_packets_do_not_reach_the_receiver(episodes):
    delivered = np.ones((3, 16), bool)
    delivered[:, 5] = False
    e = episodes
    changed = e.range_m.copy()
    changed[:, 40] = 1.0                                                         # frame of the lost packet
    a, b = [replay(x, "unsent", M, delivered) for x in (e, with_ranges(e, changed))]
    assert same(a.features, b.features)
    assert a.missing[:, 40].all()
    assert not replay(e, "unsent", M).missing[:, 40].all()


def test_single_sensor_receivers_do_not_see_the_other_sensor(episodes):
    other = make_episodes(episodes=3, seed=9)
    for name, swapped in (("sonar", ("log_range", "free_logit")), ("camera", ("range_m",))):
        fields = {f: getattr(other if f in swapped else episodes, f) for f in ("range_m", "log_range", "free_logit")}
        a = Session(episodes, "blind", M, ("sonar",))
        b = Session(Episodes(episodes.dataset, *fields.values(), episodes.site), "blind", M, ("sonar",))
        claims = np.arange(0, a.missing.size, 7)
        assert same(a.rows(TREES[name], claims), b.rows(TREES[name], claims)), name
        inputs = [network_inputs(name, s.base_inputs(), s.field_inputs("sonar") if name == "sonar" else None)[0]
                  for s in (a, b)]
        assert same(*inputs), name


# --- The packets ------------------------------------------------------------------------------------------------------

def test_rotation_serves_every_sector_once_per_cycle(episodes):
    arrived = received(episodes, "unsent")
    assert (arrived.sum(2)[:, ::8] == M).all() and arrived.sum() == 3 * 16 * M
    assert (arrived[:, :64].sum(1) == 1).all() and (arrived[:, 64:].sum(1) == 1).all()


def test_episodes_never_cross_a_gap():
    runs = [np.arange(0, 300), np.arange(300, 420), np.arange(420, 548)]
    index = cut_runs(runs)
    assert index.shape == (3, 128) and (index[:, 0] == [0, 128, 420]).all()


# --- The range field --------------------------------------------------------------------------------------------------

def test_range_field_without_sonar_is_the_camera(episodes):
    silent = replay(episodes, "unsent", M, np.zeros((3, 16), bool))
    field = range_field(episodes, silent)
    x = episodes.camera_inverse_range
    np.testing.assert_allclose(field[..., 0, 2], x, atol=1e-6)
    prior = SCALE_VAR * x ** 2 + 2 * PLANE_VAR + LOCAL_VAR                       # cos^2 + sin^2 + 1 = 2
    np.testing.assert_allclose(field[..., 0, 3], np.sqrt(prior), rtol=1e-5)


def test_range_field_is_the_gaussian_process_of_the_paper(episodes):
    """Equations 5 and 6 written out for one frame, against the batched code"""
    e, i, t = episodes, 1, 77
    r = replay(e, "unsent", M)
    d, theta = np.array(e.dataset.thresholds), e.dataset.bearing_radians
    x, age = e.camera_inverse_range[i], r.age[i, t]
    seen = np.flatnonzero(np.isfinite(age))
    _, midpoint, variance = inverse_range_bins(d)
    bins = r.held_events[i, t, seen].sum(-1).astype(int)
    then = (t - age[seen]).astype(int)

    def covariance(s, ts, j, tj):
        value = (SCALE_VAR * x[ts, s] * x[tj, j] + PLANE_VAR * (np.cos(theta[s] - theta[j]) + 1)
                 + LOCAL_VAR * bearing_kernel(e.dataset.sectors)[s, j])
        return value * np.exp(-abs(ts - tj) / TIME_SCALE)
    n = range(len(seen))
    K = np.array([[covariance(seen[a], then[a], seen[b], then[b]) for b in n] for a in n])
    K += np.diag(variance[bins] + RESIDUAL_STD ** 2)
    discrepancy = midpoint[bins] - x[then, seen]
    field = range_field(e, r)
    for s in range(0, e.dataset.sectors, 5):
        k = np.array([covariance(s, t, seen[a], then[a]) for a in n])
        mean = x[t, s] + k @ np.linalg.solve(K, discrepancy)
        std = np.sqrt(covariance(s, t, s, t) - k @ np.linalg.solve(K, k))
        eta = (mean - d[1] / d) / np.sqrt(std ** 2 + RESIDUAL_STD ** 2)
        np.testing.assert_allclose(field[i, t, s, :, 2:], [[mean, std]] * 4, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(field[i, t, s, :, 0], norm.cdf(eta), atol=1e-4)


# --- Risk control -----------------------------------------------------------------------------------------------------

def claims(rng, episodes, noise):
    """Posteriors that are calibrated up to noise, and the matching events"""
    q = rng.beta(0.3, 0.3, (episodes, 8, 4, 4))
    y = rng.random(q.shape) < np.clip(q + noise * rng.normal(size=(episodes, 1, 1, 1)), 0, 1)
    return q, y, np.ones(q.shape, bool)


def test_threshold_controls_the_error():
    """Over repeated draws, the error on fresh episodes exceeds alpha in about delta of the cases at most."""
    exceeded, issued, alpha = 0, 0, 0.05
    for repeat in range(60):
        rng = np.random.default_rng(repeat)
        q, y, k = zip(*[claims(rng, 20, 0.03) for _ in range(3)])
        tau = calibrate(q, y, k, levels=(alpha,))[alpha]
        _, certified, wrong = count(*claims(rng, 3000, 0.03), tau)[:3].sum(1)
        issued += certified > 0
        exceeded += wrong > alpha * certified
    assert issued > 50 and exceeded <= 12                                        # delta = 0.1, 60 repeats


def test_nothing_is_certified_without_evidence():
    rng = np.random.default_rng(0)
    q, y, k = claims(rng, 60, 0)
    assert calibrate([q], [rng.random(q.shape) < 0.5], [k]) == {0.01: -1.0, 0.02: -1.0, 0.05: -1.0}
    assert count(q, y, k, -1.0)[1].sum() == 0


def test_stricter_levels_certify_less():
    q, y, k = claims(np.random.default_rng(1), 200, 0)
    tau = calibrate([q], [y], [k])
    assert tau[0.01] <= tau[0.02] <= tau[0.05]


# --- The network ------------------------------------------------------------------------------------------------------

def test_network_is_causal_and_ignores_the_mirror():
    torch = pytest.importorskip("torch")
    from csep.network import BearingTimeNet, predict_network, set_seed
    set_seed(0)
    net = BearingTimeNet(24).eval()
    x, margin = torch.randn(2, 40, 32, 24), torch.randn(2, 40, 32, 4)
    changed = x.clone()
    changed[:, 25:] += 1
    with torch.no_grad():
        a, b = net(x, margin), net(changed, margin)
    assert torch.allclose(a[:, :25], b[:, :25], atol=1e-6) and not torch.allclose(a[:, 25:], b[:, 25:])
    q = predict_network(net, x.numpy(), margin.numpy())
    mirrored = predict_network(net, x.flip(2).numpy(), margin.flip(2).numpy())
    np.testing.assert_allclose(q, mirrored[:, :, ::-1], atol=1e-6)
