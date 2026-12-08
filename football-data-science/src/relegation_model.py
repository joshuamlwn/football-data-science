"""Poisson attack/defence model + Monte Carlo simulation of the rest of a league season.

Model: goals_home ~ Poisson(exp(mu + home + att[h] - dfn[a]))
       goals_away ~ Poisson(exp(mu        + att[a] - dfn[h]))
att/dfn get a Gaussian prior (ridge) with sd `tau` -- with only ~14 games per team the
ratings must be shrunk towards the league average. Parameter uncertainty is propagated
by sampling ratings from the Laplace (normal) approximation of the posterior.
"""
import numpy as np
import pandas as pd


def load(data_dir):
    res = pd.read_csv(f"{data_dir}/results_r1_14.csv")
    fx = pd.read_csv(f"{data_dir}/fixtures_remaining_r15_38.csv", header=None,
                     names=["round", "home", "away"])
    return res, fx


def _design(res, teams):
    idx = {t: i for i, t in enumerate(teams)}
    n, T = len(res), len(teams)
    # params: [mu, home, att(T), dfn(T)]
    X = np.zeros((2 * n, 2 + 2 * T))
    y = np.zeros(2 * n)
    for k, r in enumerate(res.itertuples()):
        h, a = idx[r.home], idx[r.away]
        X[2 * k, 0] = 1; X[2 * k, 1] = 1; X[2 * k, 2 + h] = 1; X[2 * k, 2 + T + a] = -1
        X[2 * k + 1, 0] = 1; X[2 * k + 1, 2 + a] = 1; X[2 * k + 1, 2 + T + h] = -1
        y[2 * k], y[2 * k + 1] = r.hg, r.ag
    return X, y


def fit(res, tau=0.25, iters=50):
    """Penalised Poisson regression via Newton. Returns teams, theta_hat, posterior cov."""
    teams = sorted(set(res.home) | set(res.away))
    T = len(teams)
    X, y = _design(res, teams)
    P = np.zeros(2 + 2 * T)
    P[2:] = 1.0 / tau ** 2
    P = np.diag(P)
    th = np.zeros(2 + 2 * T); th[0] = np.log(y.mean())
    for _ in range(iters):
        lam = np.exp(X @ th)
        g = X.T @ (y - lam) - P @ th
        H = X.T @ (lam[:, None] * X) + P
        step = np.linalg.solve(H, g)
        th = th + step
        if np.abs(step).max() < 1e-9:
            break
    lam = np.exp(X @ th)
    H = X.T @ (lam[:, None] * X) + P
    return teams, th, np.linalg.inv(H)


def table_now(res):
    pts = {}; gf = {}; ga = {}
    for r in res.itertuples():
        for t, f, a in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            gf[t] = gf.get(t, 0) + f; ga[t] = ga.get(t, 0) + a
            pts[t] = pts.get(t, 0) + (3 if f > a else 1 if f == a else 0)
    return pd.DataFrame({"pts": pd.Series(pts), "gf": pd.Series(gf), "ga": pd.Series(ga)})


def simulate(res, fx, tau=0.25, n_sims=10000, seed=7, param_uncertainty=True):
    rng = np.random.default_rng(seed)
    teams, th, cov = fit(res, tau)
    T = len(teams); idx = {t: i for i, t in enumerate(teams)}
    base = table_now(res).loc[teams]
    pts0, gf0, ga0 = base.pts.values, base.gf.values, base.ga.values
    h_i = fx.home.map(idx).values; a_i = fx.away.map(idx).values
    M = len(fx)
    if param_uncertainty:
        draws = rng.multivariate_normal(th, cov, size=n_sims)
    else:
        draws = np.tile(th, (n_sims, 1))
    mu, hm = draws[:, 0:1], draws[:, 1:2]
    att, dfn = draws[:, 2:2 + T], draws[:, 2 + T:]
    lam_h = np.exp(mu + hm + att[:, h_i] - dfn[:, a_i])
    lam_a = np.exp(mu + att[:, a_i] - dfn[:, h_i])
    hg = rng.poisson(lam_h); ag = rng.poisson(lam_a)
    pts = np.tile(pts0, (n_sims, 1)).astype(float)
    gf = np.tile(gf0, (n_sims, 1)).astype(float)
    ga = np.tile(ga0, (n_sims, 1)).astype(float)
    hw, aw, dr = hg > ag, ag > hg, hg == ag
    for m in range(M):
        pts[:, h_i[m]] += 3 * hw[:, m] + dr[:, m]
        pts[:, a_i[m]] += 3 * aw[:, m] + dr[:, m]
        gf[:, h_i[m]] += hg[:, m]; ga[:, h_i[m]] += ag[:, m]
        gf[:, a_i[m]] += ag[:, m]; ga[:, a_i[m]] += hg[:, m]
    # rank: points, goal difference, goals for, random tiebreak
    key = pts * 1e6 + (gf - ga + 200) * 1e3 + gf + rng.random(pts.shape) * 0.5
    order = np.argsort(-key, axis=1)
    pos = np.empty_like(order)
    rows = np.arange(n_sims)[:, None]
    pos[rows, order] = np.arange(1, T + 1)[None, :]
    return dict(teams=teams, pos=pos, pts=pts, theta=th, cov=cov)


def summarize(sim):
    teams, pos = sim["teams"], sim["pos"]
    df = pd.DataFrame({
        "team": teams,
        "p_relegation": (pos >= 18).mean(0),
        "exp_pos": pos.mean(0),
        "exp_pts": sim["pts"].mean(0),
    }).sort_values("p_relegation", ascending=False).reset_index(drop=True)
    return df


def ratings(sim):
    teams = sim["teams"]; T = len(teams); th = sim["theta"]
    return pd.DataFrame({"team": teams, "attack": th[2:2 + T], "defence": th[2 + T:]})
