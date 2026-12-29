"""
Simulates the marketing dataset for "Velora", a fictional direct-to-consumer brand.

Why simulate people instead of just random rows?
Because we can switch a channel OFF, re-run the same people with the same luck, and count
the orders that disappear. That is the true causal effect, which no real business can observe.
It lets us score every attribution method against the right answer.

Run:  python generate_data.py      (under a minute; writes ./data)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "data"
START = pd.Timestamp("2026-07-01")
DAYS = 90
N_PEOPLE = 30_000
SEED = 7

# p = daily chance of being shown the ad, ctr = click rate,
# b_imp / b_click = how much one impression / click really raises the chance of buying (log-odds).
CH = {
    "youtube":          dict(p=.045, ctr=.012, b_imp=.24, b_click=.45, cpm=110, cpc=0,   platform="google"),
    "meta_prospecting": dict(p=.060, ctr=.035, b_imp=.12, b_click=.45, cpm=85, cpc=0,   platform="meta"),
    "meta_retargeting": dict(p=.120, ctr=.040, b_imp=.03, b_click=.10, cpm=190, cpc=0,   platform="meta"),
    "display":          dict(p=.040, ctr=.004, b_imp=.02, b_click=.10, cpm=60,  cpc=0,   platform="dsp"),
    "generic_search":   dict(b_click=.90, cpm=0, cpc=3.0, platform="google"),
    "brand_search":     dict(b_click=.03, cpm=0, cpc=1.5, platform="google"),
    "affiliate":        dict(b_click=.00, cpm=0, cpc=0,   platform="affiliate"),   # paid 10% commission
    "email":            dict(b_click=.40, cpm=0, cpc=0,   platform="email"),       # flat monthly fee
    "organic_search":   dict(b_click=.00, cpm=0, cpc=0,   platform="none"),
    "direct":           dict(b_click=.00, cpm=0, cpc=0,   platform="none"),
}
NAMES = list(CH)
MARKETING = NAMES[:8]
CAMPAIGNS = {
    "youtube": ["YT_Reach", "YT_Demand"], "meta_prospecting": ["META_Broad", "META_Lookalike"],
    "meta_retargeting": ["META_Cart", "META_Viewers"], "display": ["DSP_Awareness", "DSP_Retarget"],
    "generic_search": ["SEM_Category", "SEM_Competitor"], "brand_search": ["SEM_Brand"],
    "affiliate": ["AFF_Coupon"], "email": ["EM_Weekly"],
    "organic_search": ["(none)"], "direct": ["(none)"],
}


def simulate(n, seed, off=None, record=False):
    """Walk n people through DAYS days. `off` maps channel -> boolean array of people who cannot
    receive it. The random draws do not depend on `off`, so two runs differ only by the channel."""
    rng = np.random.default_rng(seed)
    off = off or {}
    on = {c: ~off.get(c, np.zeros(n, bool)) for c in NAMES}

    # Who these people are. "In market" people both see more ads and buy more: that is the
    # selection bias that makes attribution hard.
    returning = rng.random(n) < .25
    need = rng.normal(size=n)
    in_mkt = rng.random(n) < .40
    m_start, m_len = rng.uniform(-15, 85, n), rng.exponential(16, n) + 3
    subscriber = np.where(returning, rng.random(n) < .7, rng.random(n) < .12)

    stock = np.zeros(n)                       # ad effect remembered so far, fades 8% a day
    last_visit = np.full(n, -99)
    alive = np.ones(n, bool)
    conv_day = np.full(n, -1)
    log = []

    def add(mask, ch, kind, day, hour):
        if record and mask.any():
            i = np.flatnonzero(mask)
            log.append(pd.DataFrame(dict(person=i, ch=ch, kind=kind, t=day + hour[i] / 24)))

    for d in range(DAYS):
        U = rng.random((n, 26))               # all of today's luck, drawn once
        hr = U[:, 20] * 14 + 6
        active = in_mkt & (d >= m_start) & (d <= m_start + m_len)
        visited = (d - last_visit) <= 14
        stock *= .92
        visit_today = np.zeros(n, bool)

        def serve(k, ch, p):
            nonlocal stock, visit_today
            see = alive & on[ch] & (U[:, k] < p)
            click = see & (U[:, k + 1] < CH[ch]["ctr"])
            stock = stock + see * CH[ch]["b_imp"] + click * CH[ch]["b_click"]
            visit_today |= click
            h = 6 + (U[:, k] * 9973 % 1) * 12
            add(see, ch, "impression", d, h); add(click, ch, "click", d, h + .02)

        def visit(k, ch, p):
            nonlocal stock, visit_today
            click = alive & on[ch] & (U[:, k] < p)
            stock = stock + click * CH[ch]["b_click"]
            visit_today |= click
            add(click, ch, "click", d, 6 + (U[:, k] * 9973 % 1) * 12)

        serve(0, "youtube", CH["youtube"]["p"] * np.exp(.2 * need - .02))
        serve(2, "meta_prospecting", CH["meta_prospecting"]["p"] * (1 + .5 * active))
        serve(4, "meta_retargeting", CH["meta_retargeting"]["p"] * visited)
        serve(6, "display", CH["display"]["p"] + .08 * visited)
        visit(8, "generic_search", .0008 + .022 * active)
        visit(9, "brand_search", .0008 + .014 * active + .010 * np.tanh(stock))
        visit(10, "email", .035 * subscriber * ((d % 7) == 2))
        visit(11, "organic_search", .0015 + .018 * active + .004 * np.tanh(stock))
        visit(12, "direct", .0015 + .012 * active + .006 * returning)
        last_visit = np.where(visit_today, d, last_visit)

        # Does this person buy today? Ad effect saturates (tanh), so touches overlap.
        z = -8.3 + 2.9 * active + .45 * need + .6 * returning + 2.0 * np.tanh(stock / 2.0)
        buy = alive & (U[:, 13] < 1 / (1 + np.exp(-z)))

        # A buyer still has to reach the site. They often type the brand name, and many look for a
        # coupon at checkout. These touches come last, but the decision was already made.
        need_route = buy & ~visit_today
        r = U[:, 14]
        buy_h = np.maximum(hr, 19) + U[:, 15] * 3
        brand = need_route & (r < .42) & on["brand_search"]
        organic = need_route & ~brand & (r < .62)
        add(brand, "brand_search", "click", d, buy_h - .3)
        add(organic, "organic_search", "click", d, buy_h - .3)
        add(need_route & ~brand & ~organic, "direct", "click", d, buy_h - .3)
        add(buy & (U[:, 16] < .22) & on["affiliate"], "affiliate", "click", d, buy_h - .1)

        conv_day[buy] = d
        if record and buy.any():
            i = np.flatnonzero(buy)
            log.append(pd.DataFrame(dict(person=i, ch="ORDER", kind="order", t=d + buy_h[i] / 24)))
        alive &= ~buy

    ev = pd.concat(log, ignore_index=True) if record else None
    return conv_day, ev, returning, subscriber


def orders_without(channels):
    everyone = np.ones(N_PEOPLE, bool)
    return int((simulate(N_PEOPLE, SEED, {c: everyone for c in channels})[0] >= 0).sum())


def run_lift_test(item, n):
    k, c = item
    held = np.random.default_rng(100 + k).random(n) < .5
    cv = simulate(n, 200 + k, {c: held})[0] >= 0
    return dict(channel=c, test_type="geo holdout" if c == "brand_search" else "audience holdout",
                exposed_people=int((~held).sum()), exposed_orders=int(cv[~held].sum()),
                holdout_people=int(held.sum()), holdout_orders=int(cv[held].sum()))


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED + 1)
    conv, ev, returning, subscriber = simulate(N_PEOPLE, SEED, record=True)
    total = int((conv >= 0).sum())
    print(f"{N_PEOPLE:,} people, {total:,} orders ({total/N_PEOPLE:.1%})")

    # ---------- the hidden right answer, plus the lift tests Velora already ran ----------
    # Lift tests: a separate audience of 200,000 split 50/50 at random. Runs go in parallel.
    n_test, tested = 200_000, ["youtube", "meta_prospecting", "meta_retargeting", "brand_search"]
    with ProcessPoolExecutor() as pool:
        truth_runs = list(pool.map(orders_without, [[c] for c in MARKETING] + [MARKETING]))
        test_runs = list(pool.map(run_lift_test, enumerate(tested), [n_test] * len(tested)))
    truth = pd.DataFrame(dict(channel=MARKETING + ["ALL_MARKETING_OFF"],
                              true_incremental_orders=[total - x for x in truth_runs]))
    truth.to_csv(OUT / "ground_truth_SIMULATION_ONLY.csv", index=False)
    print(truth.to_string(index=False))

    # ---------- turn people into the messy raw files an analyst actually gets ----------
    orders = ev[ev.ch == "ORDER"].copy()
    tp = ev[ev.ch != "ORDER"].copy()
    n_dev = rng.choice([1, 2, 3], N_PEOPLE, p=[.55, .35, .10])
    dev_id = lambda p, k: np.char.add(np.char.add("d", (p * 3 + k).astype(str)), "")
    tp["k"] = (rng.random(len(tp)) * n_dev[tp.person]).astype(int)
    tp["device_id"] = dev_id(tp.person.to_numpy(), tp.k.to_numpy())
    dev_type = rng.choice(["mobile", "desktop", "tablet"], N_PEOPLE * 3, p=[.62, .32, .06])
    tp["device_type"] = dev_type[tp.person * 3 + tp.k]
    tp["event_ts"] = (START + pd.to_timedelta(tp.t, unit="D")).dt.floor("s")
    consent = rng.random(N_PEOPLE) > .10
    tp["consent"] = np.where(consent[tp.person], "granted", "denied")
    tp["channel"] = tp.ch
    tp["platform"] = tp.ch.map(lambda c: CH[c]["platform"])
    camp = np.empty(len(tp), object)
    for c, names in CAMPAIGNS.items():
        m = (tp.ch == c).to_numpy(); camp[m] = rng.choice(names, m.sum())
    tp["campaign"] = camp
    tp = tp.sort_values("event_ts")
    clean = tp.copy()                                            # used for spend: you pay for all of it

    bots = pd.DataFrame(dict(device_id=np.repeat([f"bot{i}" for i in range(12)], 250), channel="display",
                             platform="dsp", campaign="DSP_Awareness", kind="click", device_type="desktop", consent="granted"))
    bots["event_ts"] = (START + pd.to_timedelta(rng.uniform(0, 4, len(bots)) + 40, unit="D")).floor("s")
    tp = pd.concat([tp, bots]).sort_values("event_ts").reset_index(drop=True)
    tp["event_id"] = "e" + tp.index.astype(str)
    tp = pd.concat([tp, tp.sample(frac=.015, random_state=1)]).sort_values("event_ts")   # double-fired tags
    tp = tp.rename(columns={"kind": "event_type"})[
        ["event_id", "event_ts", "device_id", "device_type", "platform", "channel", "campaign", "event_type", "consent"]]
    tp.to_csv(OUT / "touchpoints.csv", index=False)

    # identity map: which device belongs to which customer, where a login lets us know
    idm = []
    known = subscriber | returning | (conv >= 0)
    for p in np.flatnonzero(known):
        for k in range(n_dev[p]):
            if k == 0 or rng.random() < .70:
                idm.append((f"d{p*3+k}", f"c{p}"))
    pd.DataFrame(idm, columns=["device_id", "customer_id"]).to_csv(OUT / "identity_map.csv", index=False)

    o = pd.DataFrame(dict(customer_id="c" + orders.person.astype(str),
                          order_ts=(START + pd.to_timedelta(orders.t, unit="D")).dt.floor("s"),
                          revenue=np.round(rng.lognormal(np.log(110), .45, len(orders)), 2),
                          customer_type=np.where(returning[orders.person], "returning", "new"),
                          status=rng.choice(["complete", "refunded"], len(orders), p=[.96, .04])))
    o = o.sort_values("order_ts").reset_index(drop=True)
    o.insert(0, "order_id", ["o" + str(i) for i in range(len(o))])
    o.to_csv(OUT / "orders.csv", index=False)

    # spend by day and campaign
    clean["date"] = clean.event_ts.dt.date
    s = clean.pivot_table(index=["date", "channel", "campaign"], columns="kind", values="device_id",
                          aggfunc="count", fill_value=0).reset_index()
    s["spend"] = s.impression * s.channel.map(lambda c: CH[c]["cpm"]) / 1000 + s.click * s.channel.map(lambda c: CH[c]["cpc"])
    aff = orders.person.isin(clean[clean.channel == "affiliate"].person)
    aff_rev = o[o.customer_id.isin("c" + orders.person[aff].astype(str))].revenue.sum()
    m = s.channel == "affiliate"; s.loc[m, "spend"] = .10 * aff_rev * s.click[m] / s.click[m].sum()
    m = s.channel == "email"; s.loc[m, "spend"] = 900 / m.sum()
    s = s[~s.channel.isin(["organic_search", "direct"])].rename(columns={"impression": "impressions", "click": "clicks"})
    s["spend"] = s.spend.round(2)
    s.to_csv(OUT / "spend.csv", index=False)
    lift = pd.DataFrame(test_runs)                               # media cost of the exposed half of each test
    lift["exposed_spend"] = (lift.channel.map(s.groupby("channel").spend.sum()) / N_PEOPLE * lift.exposed_people).round(2)
    lift.to_csv(OUT / "lift_tests.csv", index=False)
    print(s.groupby("channel").spend.sum().round(0).to_string())
    print("touchpoint rows:", len(tp), " revenue:", round(o.revenue.sum()))


if __name__ == "__main__":
    main()
