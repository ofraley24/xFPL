"""
Does a club-specific game-state model add predictive information over a
lambda-only model?

Five models, all driven by the SAME pre-match walk-forward pi-rating lambdas:

  M0    static independent Poisson(lam_h) x Poisson(lam_a)
  M0rho static Dixon-Coles (the project's current model, rho fitted)
  M1    minute-by-minute score simulation, time-of-match profile only
        (sanity check: should reproduce M0)
  M2    + league-wide game-state multipliers (how scoring intensity moves
        with the scoreline, estimated conditional on lambda)
  M2L   M2 with league-specific state/time effects
  M3    M2L + club-specific attacking and defensive state multipliers,
        walk-forward, shrunk toward the club's own overall level

In every simulation the per-match intensity is rescaled so expected goals
equal lam_h / lam_a exactly -- the state model only reshapes HOW the goals
arrive, never how many. Any difference vs M0 is dynamics, not strength.

Intensity for the home side at minute t in score state (i, j):
    r_h = c_h * lam_h/95 * T[bin(t)] * L[s] * A_home[s] * D_away[-s]
with s = clip(i - j, -2, 2). A = club's xG-for multiplier in that state,
D = opponent's xG-against multiplier in its own state; both relative to the
league state effect and the club's own overall level, shrunk with prior
strength K (in xG units), accumulators decayed by delta per match played.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

rng = np.random.default_rng(7)
G = 11
N_BINS = 7
TEST_START = pd.Timestamp("2024-08-01")
EVAL_START = pd.Timestamp("2015-08-01")  # one season burn-in for ratings + club features
LEAGUES = ["EPL", "Bundesliga", "La_liga", "Ligue_1", "RFPL", "Serie_A"]

# ---------------------------------------------------------------- data
matches = pd.read_pickle("matches.pkl")
matches = matches[matches.match_id.notna()].copy()
matches["match_id"] = matches.match_id.astype(int)
matches = matches.sort_values(["date", "league", "home_team"], kind="mergesort").reset_index(drop=True)
matches["idx"] = np.arange(len(matches))
rho = json.load(open("params_used.json"))["rho"]

pieces = pd.read_pickle("pieces.pkl")
pieces = pieces.merge(matches[["match_id", "idx", "league", "date", "lam_h", "lam_a"]], on="match_id")
pieces["lam_own"] = np.where(pieces.side == 0, pieces.lam_h, pieces.lam_a)
pieces["e0"] = pieces.minutes / 95.0 * pieces.lam_own
train_pieces = pieces[pieces.date < TEST_START]


# ---------------------------------------------------------------- league GLM
def fit_poisson(df):
    """npxg ~ Poisson(e0 * exp(b0 + b_state + b_bin)), state ref = level, bin ref = 0."""
    agg = df.groupby(["state", "tbin"]).agg(y=("npxg", "sum"), e=("e0", "sum")).reset_index()
    X = np.zeros((len(agg), 1 + 4 + 6))
    X[:, 0] = 1
    for k, s in enumerate([-2, -1, 1, 2]):
        X[:, 1 + k] = agg.state.values == s
    for b in range(1, 7):
        X[:, 4 + b] = agg.tbin.values == b
    y, e = agg.y.values, agg.e.values

    def nll(beta):
        eta = X @ beta
        mu = e * np.exp(eta)
        return -(y * eta - mu).sum(), -(X.T @ (y - mu))

    beta = minimize(nll, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
    L = np.ones(5)
    L[[0, 1, 3, 4]] = np.exp(beta[1:5])
    T = np.ones(7)
    T[1:] = np.exp(beta[5:])
    return np.exp(beta[0]), L, T


b0_pool, L_pool, T_pool = fit_poisson(train_pieces)
league_fx = {lg: fit_poisson(train_pieces[train_pieces.league == lg]) for lg in LEAGUES}

print("League-wide state multipliers (conditional on lambda, rel. to level):")
print("  pooled  ", " ".join(f"{s:+d}:{v:.3f}" for s, v in zip(range(-2, 3), L_pool)))
for lg in LEAGUES:
    print(f"  {lg:10s}", " ".join(f"{s:+d}:{v:.3f}" for s, v in zip(range(-2, 3), league_fx[lg][1])))
print("Time profile (pooled, rel. to 0-15):", np.round(T_pool, 3))

# expected npxG per piece under the league-specific model (used for club O/E)
b0_arr = pieces.league.map({lg: league_fx[lg][0] for lg in LEAGUES}).values
L_arr = np.stack([league_fx[lg][1] for lg in LEAGUES])
T_arr = np.stack([league_fx[lg][2] for lg in LEAGUES])
li = pieces.league.map({lg: i for i, lg in enumerate(LEAGUES)}).values
pieces["e_full"] = pieces.e0.values * b0_arr * L_arr[li, pieces.state.values + 2] * T_arr[li, pieces.tbin.values]

# per (match, side): observed and expected xG-for by own state -> 5-vectors
M = len(matches)
obs = np.zeros((M, 2, 5))
exp_ = np.zeros((M, 2, 5))
np.add.at(obs, (pieces.idx.values, pieces.side.values, pieces.state.values + 2), pieces.npxg.values)
np.add.at(exp_, (pieces.idx.values, pieces.side.values, pieces.state.values + 2), pieces.e_full.values)

home_key = list(zip(matches.league, matches.home_team))
away_key = list(zip(matches.league, matches.away_team))


# ---------------------------------------------------------------- club features
def club_multipliers(K, delta, K0=5.0):
    """Walk-forward. Returns A (M,2,5) attack shape and D (M,2,5) defence shape,
    each computed from matches strictly before this one."""
    acc = {}
    A = np.ones((M, 2, 5))
    D = np.ones((M, 2, 5))

    def shape(o, e):
        R = (o.sum() + K0) / (e.sum() + K0)
        return ((o + K * R) / (e + K)) / R

    for i in range(M):
        keys = (home_key[i], away_key[i])
        for sd in (0, 1):
            st = acc.get(keys[sd])
            if st is not None:
                A[i, sd] = shape(st[0], st[1])
                D[i, sd] = shape(st[2], st[3])
        for sd in (0, 1):
            k = keys[sd]
            st = acc.setdefault(k, [np.zeros(5), np.zeros(5), np.zeros(5), np.zeros(5)])
            for j in range(4):
                st[j] *= delta
            st[0] += obs[i, sd]
            st[1] += exp_[i, sd]
            # xG conceded in own state s == opponent's xG-for in state -s
            st[2] += obs[i, 1 - sd][::-1]
            st[3] += exp_[i, 1 - sd][::-1]
    return A, D


# ---------------------------------------------------------------- simulation
SI = np.clip(np.subtract.outer(np.arange(G), np.arange(G)), -2, 2) + 2  # home-perspective state idx
BIN_OF_MIN = np.minimum(np.arange(95) // 15, 6)


def simulate(lh, la, Tprof, mult_h, mult_a, iters=5):
    """lh, la (N,), Tprof (N,7), mult_h/mult_a (N,5) intensity multipliers by
    the scoring side's OWN state. Returns (N,3) P(H,D,A)."""
    N = len(lh)
    mh = mult_h[:, SI]              # (N,G,G), home in state SI
    ma = mult_a[:, 4 - SI]          # away's own state is the negation
    ch = np.ones(N)
    ca = np.ones(N)
    for _ in range(iters):
        P = np.zeros((N, G, G))
        P[:, 0, 0] = 1.0
        for t in range(95):
            tb = Tprof[:, BIN_OF_MIN[t]][:, None, None]
            rh = (ch * lh / 95)[:, None, None] * tb * mh
            ra = (ca * la / 95)[:, None, None] * tb * ma
            ph = 1 - np.exp(-rh)
            pa = 1 - np.exp(-ra)
            new = P * (1 - ph) * (1 - pa)
            new[:, 1:, :] += (P * ph * (1 - pa))[:, :-1, :]
            new[:, :, 1:] += (P * pa * (1 - ph))[:, :, :-1]
            new[:, 1:, 1:] += (P * ph * pa)[:, :-1, :-1]
            P = new
        eh = (P.sum(2) * np.arange(G)).sum(1)
        ea = (P.sum(1) * np.arange(G)).sum(1)
        ch *= lh / eh
        ca *= la / ea
    pH = np.tril(P, -1).sum((1, 2))
    pD = np.trace(P, axis1=1, axis2=2)
    pA = np.triu(P, 1).sum((1, 2))
    out = np.stack([pH, pD, pA], 1)
    return out / out.sum(1, keepdims=True)


def static_probs(lh, la, rho_):
    x = np.arange(G)
    ph = poisson.pmf(x[None, :], lh[:, None])
    pa = poisson.pmf(x[None, :], la[:, None])
    P = ph[:, :, None] * pa[:, None, :]
    P[:, 0, 0] *= 1 - lh * la * rho_
    P[:, 0, 1] *= 1 + lh * rho_
    P[:, 1, 0] *= 1 + la * rho_
    P[:, 1, 1] *= 1 - rho_
    P /= P.sum((1, 2), keepdims=True)
    out = np.stack([np.tril(P, -1).sum((1, 2)), np.trace(P, axis1=1, axis2=2),
                    np.triu(P, 1).sum((1, 2))], 1)
    return out


# ---------------------------------------------------------------- scoring
y = np.where(matches.home_goals > matches.away_goals, 0,
             np.where(matches.home_goals == matches.away_goals, 1, 2))
Y = np.eye(3)[y]
is_draw = (y == 1).astype(float)
ev_mask = (matches.date >= EVAL_START) & (matches.date < TEST_START)
te_mask = matches.date >= TEST_START
ev_idx = np.where(ev_mask)[0]
te_idx = np.where(te_mask)[0]


def per_match_scores(P, idx):
    p = np.clip(P[idx], 1e-12, 1)
    ll = -np.log(p[np.arange(len(idx)), y[idx]])
    cum = np.cumsum(p, 1)[:, :2]
    ob = np.cumsum(Y[idx], 1)[:, :2]
    rps = ((cum - ob) ** 2).sum(1) / 2
    d = is_draw[idx]
    dll = -(d * np.log(p[:, 1]) + (1 - d) * np.log(1 - p[:, 1]))
    return ll, rps, dll


lh_all = matches.lam_h.values
la_all = matches.lam_a.values
lg_idx = matches.league.map({lg: i for i, lg in enumerate(LEAGUES)}).values
ones5 = np.ones((M, 5))

models = {}
models["M0"] = static_probs(lh_all, la_all, 0.0)
models["M0rho"] = static_probs(lh_all, la_all, rho)
Tp = np.tile(T_pool, (M, 1))
models["M1"] = simulate(lh_all, la_all, Tp, ones5, ones5)
Lp = np.tile(L_pool, (M, 1))
models["M2"] = simulate(lh_all, la_all, Tp, Lp, Lp)
Tl = T_arr[lg_idx]
Ll = L_arr[lg_idx]
models["M2L"] = simulate(lh_all, la_all, Tl, Ll, Ll)

# ---- tune club K / delta on the training evaluation window only
print("\nTuning club multipliers on 2015-08 .. 2024-07 (training window):")
base_ll = per_match_scores(models["M2L"], ev_idx)[0].mean()
best = None
grid = []
for delta in (1.0, 0.99, 0.97):
    for K in (1.0, 3.0, 10.0, 30.0):
        A, D = club_multipliers(K, delta)
        mh = Ll * A[:, 0, :] * D[:, 1, ::-1]   # home attack in s x away defence in -s
        ma = Ll * A[:, 1, :] * D[:, 0, ::-1]
        Pm = simulate(lh_all[ev_idx], la_all[ev_idx], Tl[ev_idx], mh[ev_idx], ma[ev_idx])
        full = np.zeros((M, 3))
        full[ev_idx] = Pm
        llv = per_match_scores(full, ev_idx)[0].mean()
        grid.append((delta, K, llv - base_ll))
        print(f"  delta={delta:<5} K={K:<5} logloss vs M2L: {llv - base_ll:+.6f}")
        if best is None or llv < best[2]:
            best = (delta, K, llv)
delta_b, K_b, _ = best
print(f"chosen on train: delta={delta_b}, K={K_b}")

A, D = club_multipliers(K_b, delta_b)
mh = Ll * A[:, 0, :] * D[:, 1, ::-1]
ma = Ll * A[:, 1, :] * D[:, 0, ::-1]
models["M3"] = simulate(lh_all, la_all, Tl, mh, ma)
np.save("A_club.npy", A)
np.save("D_club.npy", D)

# ---------------------------------------------------------------- results
def table(idx, label):
    print(f"\n=== {label}: n={len(idx)}, draw rate {is_draw[idx].mean():.4f} ===")
    print(f"{'model':6s} {'1X2 logloss':>12s} {'RPS':>9s} {'draw logloss':>13s} {'mean P(D)':>10s}")
    for k, P in models.items():
        ll, rps, dll = per_match_scores(P, idx)
        print(f"{k:6s} {ll.mean():12.5f} {rps.mean():9.5f} {dll.mean():13.5f} {P[idx, 1].mean():10.4f}")


table(ev_idx, "Training window 2015-08..2024-07")
table(te_idx, "TEST 2024-08 onward (held out)")


def boot_diff(a, b, idx, n=2000):
    """mean(score_a - score_b), negative = a better. Resample matches."""
    d = a - b
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), np.percentile(bs, [2.5, 97.5]), (bs < 0).mean()


print("\nPaired differences on TEST (negative = first model better), 95% bootstrap CI:")
pairs = [("M2", "M0rho"), ("M2L", "M2"), ("M3", "M2L"), ("M3", "M0rho")]
for a, b in pairs:
    for name, j in (("1X2 logloss", 0), ("RPS", 1), ("draw logloss", 2)):
        sa = per_match_scores(models[a], te_idx)[j]
        sb = per_match_scores(models[b], te_idx)[j]
        m_, ci, pw = boot_diff(sa, sb, te_idx)
        print(f"  {a:4s} vs {b:5s} {name:13s} {m_:+.6f}  [{ci[0]:+.6f}, {ci[1]:+.6f}]  first better in {pw:.1%}")


# ---- conditional value regression on the draw outcome
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_logit(X, yv):
    def f(b):
        z = X @ b
        return (np.logaddexp(0, z) - yv * z).sum(), X.T @ (1 / (1 + np.exp(-z)) - yv)
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


base = logit(models["M2L"][te_idx, 1])
adj = logit(models["M3"][te_idx, 1]) - base
Xr = np.column_stack([np.ones(len(te_idx)), base, adj])
yr = is_draw[te_idx]
coef = fit_logit(Xr, yr)
bs = []
for _ in range(1000):
    r = rng.integers(0, len(yr), len(yr))
    bs.append(fit_logit(Xr[r], yr[r]))
bs = np.array(bs)
print("\nConditional regression on TEST: 1[draw] ~ logit P_M2L(D) + [logit P_M3(D) - logit P_M2L(D)]")
for n_, k in (("intercept", 0), ("logit M2L", 1), ("club adj", 2)):
    lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
    print(f"  {n_:10s} {coef[k]:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

dd = models["M3"][:, 1] - models["M2L"][:, 1]
print("\nSize of the club adjustment to P(draw), test window:")
print("  sd {:.4f}, 5th pct {:+.4f}, 95th pct {:+.4f}, max |adj| {:.4f}".format(
    dd[te_idx].std(), *np.percentile(dd[te_idx], [5, 95]), np.abs(dd[te_idx]).max()))
dd2 = models["M2L"][:, 1] - models["M0rho"][:, 1]
print("Size of the league-state adjustment (M2L - M0rho) to P(draw), test window:")
print("  mean {:+.4f}, sd {:.4f}".format(dd2[te_idx].mean(), dd2[te_idx].std()))

out = matches[["match_id", "league", "date", "home_team", "away_team", "home_goals", "away_goals",
               "lam_h", "lam_a"]].copy()
for k, P in models.items():
    out[f"pH_{k}"], out[f"pD_{k}"], out[f"pA_{k}"] = P[:, 0], P[:, 1], P[:, 2]
out.to_csv("club_state_predictions.csv", index=False)
json.dump({"L_pool": L_pool.tolist(), "T_pool": T_pool.tolist(),
           "league_L": {lg: league_fx[lg][1].tolist() for lg in LEAGUES},
           "league_T": {lg: league_fx[lg][2].tolist() for lg in LEAGUES},
           "chosen_delta": delta_b, "chosen_K": K_b,
           "tuning_grid": grid}, open("club_state_fit.json", "w"), indent=1)
