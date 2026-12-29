"""
Multi-touch attribution toolkit. Each function is one step of the pipeline, in order:

  load_and_clean -> stitch_identity -> build_journeys -> attribution models -> calibrate -> report
"""
from math import factorial
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA = Path(__file__).parent / "data"
CHANNELS = ["youtube", "meta_prospecting", "meta_retargeting", "display", "generic_search",
            "brand_search", "affiliate", "email", "organic_search", "direct"]
MARKETING = CHANNELS[:8]            # organic search and direct have no media cost
CLICK_LOOKBACK, VIEW_LOOKBACK = 30, 7   # days. A judgement call: see the sensitivity check in run_analysis.py


# ------------------------------------------------------------------ 1. clean
def load_and_clean(data=DATA, max_clicks_per_day=30):
    """Returns touches, orders, spend and a QA log of every row removed and why."""
    t = pd.read_csv(data / "touchpoints.csv", parse_dates=["event_ts"])
    o = pd.read_csv(data / "orders.csv", parse_dates=["order_ts"])
    spend = pd.read_csv(data / "spend.csv", parse_dates=["date"])
    qa = [("touchpoint rows received", len(t))]

    n = len(t); t = t.drop_duplicates("event_id"); qa.append(("duplicate events removed", n - len(t)))
    clicks = t[t.event_type == "click"]
    per_day = clicks.groupby(["device_id", clicks.event_ts.dt.date]).size()
    bots = per_day[per_day > max_clicks_per_day].index.get_level_values(0).unique()
    n = len(t); t = t[~t.device_id.isin(bots)]; qa.append(("bot events removed", n - len(t)))
    n = len(t); t = t[t.consent == "granted"]; qa.append(("events removed, no consent", n - len(t)))
    qa.append(("touchpoint rows kept", len(t)))
    qa.append(("orders received", len(o)))
    qa.append(("refunded orders excluded", int((o.status != "complete").sum())))
    return t, o, spend, qa


# ------------------------------------------------------------------ 2. identity
def stitch_identity(t, data=DATA):
    """device -> customer where a login tells us; otherwise the device stays its own 'person'."""
    idm = pd.read_csv(data / "identity_map.csv").set_index("device_id").customer_id
    t = t.copy()
    t["person"] = t.device_id.map(idm).fillna(t.device_id)
    return t


# ------------------------------------------------------------------ 3. journeys
def build_journeys(t, o, click_lookback=CLICK_LOOKBACK, view_lookback=VIEW_LOOKBACK, clicks_only=False):
    """One row per touch that is eligible for credit, for buyers AND non-buyers.
    Non-buyers matter: without them a model cannot tell a persuasive channel from a common one."""
    o = o.drop_duplicates("customer_id").set_index("customer_id")
    refunded = o.index[o.status != "complete"]
    good = o[o.status == "complete"]
    j = t[~t.person.isin(refunded)].copy()
    if clicks_only:
        j = j[j.event_type == "click"]
    j["converted"] = j.person.isin(good.index)
    j["end"] = j.person.map(good.order_ts)
    j["end"] = j.end.fillna(j.groupby("person").event_ts.transform("max"))
    j["revenue"] = j.person.map(good.revenue).fillna(0.0)
    j["age"] = (j.end - j.event_ts).dt.total_seconds() / 86400
    window = np.where(j.event_type == "click", click_lookback, view_lookback)
    j = j[(j.age >= 0) & (j.age <= window)].sort_values(["person", "event_ts"], kind="stable").reset_index(drop=True)
    g = j.groupby("person")
    j["pos"], j["n"] = g.cumcount(), g.person.transform("size")
    return j


def _by_channel(j, credit):
    return pd.Series(credit, index=j.index).groupby(j.channel).sum().reindex(CHANNELS, fill_value=0.0)


# ------------------------------------------------------------------ 4a. rule-based models
def rule_credits(j, half_life=7.0):
    """Touch-level credit under each rule. Every order's credits add to exactly 1."""
    b = j[j.converted].copy()
    first, last = b.pos == 0, b.pos == b.n - 1
    norm = lambda w: w / w.groupby(b.person).transform("sum")
    b["first_touch"] = first.astype(float)
    b["last_touch"] = last.astype(float)
    # last non-direct: direct only gets credit when there is nothing else
    nd = (b.channel != "direct")
    has = nd.groupby(b.person).transform("any")
    lastnd = b.pos.where(nd | ~has).groupby(b.person).transform("max")
    b["last_non_direct"] = (b.pos == lastnd).astype(float)
    b["linear"] = 1.0 / b.n
    b["time_decay"] = norm(pd.Series(.5 ** (b.age / half_life), index=b.index))
    pos = np.where(b.n == 1, 1.0, np.where(b.n == 2, .5, np.where(first | last, .4, .2 / (b.n - 2).clip(lower=1))))
    b["position_based"] = pos
    return b


# ------------------------------------------------------------------ 4b. Markov chain
def _transitions(j, order):
    """Turn each journey into START -> A -> B -> ORDER/NULL steps. Repeats in a row are collapsed."""
    d = j[["person", "channel", "converted"]]
    keep = (d.person != d.person.shift()) | (d.channel != d.channel.shift())
    d = d[keep].copy()
    d["c"] = d.channel.map({c: i + 1 for i, c in enumerate(CHANNELS)})
    d["state"] = d.c
    for k in range(1, order):                       # order 2 remembers the previous channel too
        prev = d.groupby("person").c.shift(k).fillna(0).astype(int)
        d["state"] = d.state + prev * 100 ** k
    d["next"] = d.groupby("person").state.shift(-1)
    start = d.groupby("person").first()
    steps = pd.concat([
        pd.DataFrame(dict(person=start.index, a=0, b=start.state.to_numpy())),
        pd.DataFrame(dict(person=d.person, a=d.state,
                          b=d.next.fillna(d.converted.map({True: -1, False: -2})).astype(int)))])
    return steps


def _removal_effects(agg):
    states = np.unique(np.r_[0, agg.a, agg.b[agg.b >= 0]])
    ix = {s: i for i, s in enumerate(states)}
    P = np.zeros((len(states), len(states))); r = np.zeros(len(states))
    for a, b, w in agg.itertuples(index=False):
        if b >= 0: P[ix[a], ix[b]] += w
        elif b == -1: r[ix[a]] += w
    tot = agg.groupby("a").w.sum().reindex(states).to_numpy()
    P /= tot[:, None]; r /= tot
    def p_order(gone=None):
        k = np.ones(len(states), bool) if gone is None else (states % 100 != gone)
        return np.linalg.solve(np.eye(k.sum()) - P[np.ix_(k, k)], r[k])[0]     # state 0 = START
    base = p_order()
    return np.array([1 - p_order(i + 1) / base for i in range(len(CHANNELS))]).clip(0)


def markov(j, order=1, boot=0, seed=0):
    """Removal effect: delete a channel from the graph, see how much the chance of an order falls."""
    n_orders = j[j.converted].person.nunique()
    s = _transitions(j, order)
    agg = s.groupby(["a", "b"]).size().rename("w").reset_index()
    re = _removal_effects(agg)
    out = pd.Series(re / re.sum() * n_orders, index=CHANNELS)
    if not boot:
        return out
    rng = np.random.default_rng(seed)
    pid = s.person.factorize()[0]; key, uniq = pd.factorize(pd.MultiIndex.from_frame(s[["a", "b"]]))
    base = pd.DataFrame(list(uniq), columns=["a", "b"]); reps = []
    for _ in range(boot):                            # resample people, not rows
        w = rng.poisson(1, pid.max() + 1)[pid]
        a = base.assign(w=np.bincount(key, w, minlength=len(base))); a = a[a.w > 0]
        x = _removal_effects(a); reps.append(x / x.sum() * n_orders)
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    return out, pd.DataFrame(dict(low=lo, high=hi), index=CHANNELS)


# ------------------------------------------------------------------ 4c. Shapley value
def shapley(j, smooth=50):
    """Each channel's fair share of the conversion rate, averaged over every order of joining the mix.
    v(S) = conversion rate of people who saw exactly the set S. Rare sets are pulled toward a
    logistic-regression estimate so that a set seen by three people cannot swing the answer."""
    K = len(CHANNELS)
    bit = j.channel.map({c: 1 << i for i, c in enumerate(CHANNELS)})
    p = pd.DataFrame(dict(person=j.person, bit=bit, y=j.converted)).drop_duplicates()
    p = p.groupby("person").agg(mask=("bit", "sum"), y=("y", "first"))
    g = p.groupby("mask").y.agg(["size", "sum"])
    masks = np.arange(1 << K)
    X = lambda m: ((np.asarray(m)[:, None] >> np.arange(K)) & 1).astype(float)
    lr = LogisticRegression(max_iter=2000).fit(X(p["mask"]), p.y.astype(int))
    prior = lr.predict_proba(X(masks))[:, 1]
    n = g["size"].reindex(masks, fill_value=0).to_numpy(); c = g["sum"].reindex(masks, fill_value=0).to_numpy()
    v = (c + smooth * prior) / (n + smooth); v[0] = 0.0
    size = X(masks).sum(1).astype(int)
    credit = np.zeros(K)
    for S, orders in g["sum"][g["sum"] > 0].items():
        s = size[S]; sub = masks[(masks & ~S) == 0]; phi = np.zeros(K)
        for i in range(K):
            if S >> i & 1:
                T = sub[(sub >> i & 1) == 0]
                w = np.array([factorial(k) * factorial(s - k - 1) / factorial(s) for k in range(s)])[size[T]]
                phi[i] = (w * (v[T | (1 << i)] - v[T])).sum()
        phi = phi.clip(0)
        credit += orders * phi / phi.sum()
    return pd.Series(credit, index=CHANNELS)


def shapley_simplified(j):
    """The shortcut version: split each order equally between the DISTINCT channels in its path."""
    b = j[j.converted].drop_duplicates(["person", "channel"])
    return (1 / b.groupby("person").channel.transform("size")).groupby(b.channel).sum().reindex(CHANNELS, fill_value=0.0)


# ------------------------------------------------------------------ 4d. data-driven (counterfactual) model
def data_driven(t, o, half_life=7.0, keep_non_events=.05, seed=0):
    """A stand-in for the idea behind Google's data-driven attribution (their exact model is private).

    1. For every person and day: did they order today, given the ads they still remember?
    2. For each real order, ask the model: how likely was it WITHOUT channel X?
    3. The drop is channel X's credit, scaled so each order hands out exactly one order of credit.

    Returns the credits and the fitted coefficients. Note that it uses the whole ad history with
    fading memory instead of a hard lookback window."""
    o1 = o.drop_duplicates("customer_id").set_index("customer_id")
    good = o1[o1.status == "complete"]
    t = t[~t.person.isin(o1.index[o1.status != "complete"])]
    end = t.person.map(good.order_ts)
    t = t[end.isna() | (t.event_ts <= end)]
    d0 = t.event_ts.min().normalize(); last_day = (t.event_ts.max().normalize() - d0).days
    pid, people = pd.factorize(t.person)
    feats = [(c, k) for c in CHANNELS for k in ("impression", "click")
             if ((t.channel == c) & (t.event_type == k)).any()]
    fcode = pd.Series(list(zip(t.channel, t.event_type))).map({f: i for i, f in enumerate(feats)}).to_numpy()
    day = (t.event_ts.dt.normalize() - d0).dt.days.to_numpy()
    n, F = len(people), len(feats)
    first = np.full(n, 999); np.minimum.at(first, pid, day)
    oday = ((pd.Series(people).map(good.order_ts).dt.normalize() - d0).dt.days).fillna(-1).to_numpy()
    stop = np.where(oday >= 0, oday, last_day)
    rng = np.random.default_rng(seed); decay = .5 ** (1 / half_life)
    stock = np.zeros((n, F)); X, y, w = [], [], []
    for d in range(last_day + 1):
        m = day == d
        stock *= decay
        np.add.at(stock, (pid[m], fcode[m]), 1.0)
        risk = (first <= d) & (d <= stop); ev = risk & (oday == d)
        samp = risk & ~ev & (rng.random(n) < keep_non_events)
        for mask, yy, ww in ((ev, 1, 1.0), (samp, 0, 1 / keep_non_events)):
            X.append(np.log1p(stock[mask])); y.append(np.full(mask.sum(), yy)); w.append(np.full(mask.sum(), ww))
    X, y, w = np.vstack(X), np.concatenate(y), np.concatenate(w)
    lr = LogisticRegression(max_iter=3000).fit(X, y, sample_weight=w)
    p = lambda A: 1 / (1 + np.exp(-(lr.intercept_ + A @ lr.coef_[0])))
    B = X[y == 1]; full = p(B); drop = np.zeros((len(B), len(CHANNELS)))
    for i, c in enumerate(CHANNELS):
        A = B.copy(); A[:, [k for k, f in enumerate(feats) if f[0] == c]] = 0
        drop[:, i] = (1 - p(A) / full).clip(0)
    tot = drop.sum(1, keepdims=True)
    norm = np.divide(drop, tot, out=np.zeros_like(drop), where=tot > 0)
    coef = pd.Series(lr.coef_[0], index=[f"{a} {b}" for a, b in feats])
    return pd.Series(norm.sum(0), index=CHANNELS), coef


# ------------------------------------------------------------------ 5. what the ad platforms would claim
def platform_claims(t, o):
    """Each platform marks its own homework: it sees only its own ads and claims the whole order.
    Meta: 7-day click or 1-day view. Google Ads: 30-day click. DSP: 30-day click or 7-day view."""
    good = o[o.status == "complete"].drop_duplicates("customer_id").set_index("customer_id")
    b = t[t.person.isin(good.index)].copy()
    b["age"] = (b.person.map(good.order_ts) - b.event_ts).dt.total_seconds() / 86400
    b = b[b.age >= 0].sort_values("event_ts")
    rules = {"google": (30, 0), "meta": (7, 1), "dsp": (30, 7), "affiliate": (30, 0), "email": (5, 0)}
    out = []
    for pf, (cl, vw) in rules.items():
        q = b[(b.platform == pf) & (((b.event_type == "click") & (b.age <= cl)) | ((b.event_type == "impression") & (b.age <= vw)))]
        out.append(q.drop_duplicates("person", keep="last").groupby("channel").size())
    return pd.concat(out).reindex(MARKETING, fill_value=0)


# ------------------------------------------------------------------ 6. lift tests and calibration
def read_lift_tests(data=DATA):
    """Difference in order rate between exposed and held-out groups, with a 95% interval."""
    L = pd.read_csv(data / "lift_tests.csv").set_index("channel")
    p1, p0 = L.exposed_orders / L.exposed_people, L.holdout_orders / L.holdout_people
    se = np.sqrt(p1 * (1 - p1) / L.exposed_people + p0 * (1 - p0) / L.holdout_people)
    for name, d in (("inc", p1 - p0), ("inc_low", p1 - p0 - 1.96 * se), ("inc_high", p1 - p0 + 1.96 * se)):
        L[name + "_orders_per_1k_spend"] = d * L.exposed_people / L.exposed_spend * 1000
    L["significant"] = L.inc_low_orders_per_1k_spend > 0
    return L


def calibrate(attributed, spend_by_channel, lift, complete_rate=1.0):
    """multiplier = incremental orders the test found / orders the MTA model gave the channel.
    Tested channels use their own multiplier. Untested ones get the average multiplier: an assumption,
    so it is labelled as such in the output."""
    a = attributed.reindex(MARKETING)
    inc = (lift.inc_orders_per_1k_spend * spend_by_channel.reindex(lift.index) / 1000 * complete_rate).clip(lower=0)
    average = inc.sum() / a[lift.index].sum()
    mult = (inc / a[lift.index]).reindex(MARKETING)
    basis = np.where(mult.notna(), "own lift test", "average multiplier (no test)")
    mult = mult.fillna(average)
    return pd.DataFrame(dict(multiplier=mult, calibrated_orders=a * mult, basis=basis))
