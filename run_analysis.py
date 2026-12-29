"""Runs the full attribution analysis, then writes the Excel report and charts.   python run_analysis.py

Creates the dataset first if data/touchpoints.csv is not there yet."""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import charts
import generate_data
import mta

OUT = Path(__file__).parent / "outputs"
GROSS_MARGIN = 0.60                  # assumed for Velora. Break-even ROAS = 1 / margin


def run():
    t, o, spend, qa = mta.load_and_clean()
    t = mta.stitch_identity(t)
    j = mta.build_journeys(t, o)
    good = o[o.status == "complete"]
    n_paths = j[j.converted].person.nunique()
    qa += [("completed orders", len(good)), ("orders with a usable journey", n_paths),
           ("orders with no journey (no consent or unlinked device)", len(good) - n_paths)]

    # --- every model, in orders ---
    rules = mta.rule_credits(j)
    M = {m: mta._by_channel(rules, rules[m]) for m in
         ["first_touch", "last_touch", "last_non_direct", "linear", "time_decay", "position_based"]}
    M["markov_order1"], ci = mta.markov(j, 1, boot=200)
    M["markov_order2"] = mta.markov(j, 2)
    M["shapley_simplified"] = mta.shapley_simplified(j)
    M["shapley"] = mta.shapley(j)
    M["data_driven"], coef = mta.data_driven(t, o)
    for k, v in M.items():
        assert abs(v.sum() - n_paths) < .03 * n_paths, k      # credit must add up to orders
    # Scale to all completed orders: assumes orders without a journey look like the ones with one.
    models = pd.DataFrame({k: v / v.sum() * len(good) for k, v in M.items()})

    # --- calibrate the model that agrees best with the lift tests ---
    lift = mta.read_lift_tests()
    ch_spend = spend.groupby("channel").spend.sum().reindex(mta.MARKETING)
    rate = len(good) / len(o)
    tested = (lift.inc_orders_per_1k_spend * ch_spend[lift.index] / 1000 * rate).clip(lower=0)
    agreement = models.loc[lift.index].sub(tested, axis=0).abs().sum().sort_values()
    base = agreement.index[0]
    cal = mta.calibrate(models[base], ch_spend, lift, rate)

    # --- scorecard ---
    aov = good.revenue.mean(); breakeven = 1 / GROSS_MARGIN
    claims = mta.platform_claims(t, o)
    sc = pd.DataFrame(dict(spend=ch_spend, platform_claimed_orders=claims, last_touch_orders=models.last_touch[mta.MARKETING],
                           mta_orders=models[base][mta.MARKETING], multiplier=cal.multiplier,
                           incremental_orders=cal.calibrated_orders, basis=cal.basis))
    sc["mta_roas"] = sc.mta_orders * aov / sc.spend
    sc["incremental_roas"] = sc.incremental_orders * aov / sc.spend
    for b in ("low", "high"):
        sc[f"iroas_{b}"] = lift[f"inc_{b}_orders_per_1k_spend"].clip(lower=0) * rate * aov / 1000
    def advice(r):
        if r.basis != "own lift test": return "Run a lift test before moving budget"
        if r.iroas_low > breakeven: return "Scale up in steps, re-test"
        if r.iroas_high < breakeven: return "Cut back, watch total orders"
        return "Hold, too close to call"
    sc["recommendation"] = sc.apply(advice, axis=1)

    # --- journeys ---
    b = j[j.converted]
    col = b[(b.person != b.person.shift()) | (b.channel != b.channel.shift())]
    paths = col.groupby("person").channel.agg(" > ".join).value_counts().head(20).rename_axis("path").reset_index(name="orders")
    per = b.groupby("person").agg(touches=("n", "first"), channels=("channel", "nunique"), days=("age", "max"))
    path_stats = per.describe(percentiles=[.25, .5, .75, .9]).round(1).rename_axis("statistic").reset_index()

    # --- campaigns: split each channel's incremental orders by its campaigns' linear credit ---
    lin = rules.groupby(["channel", "campaign"]).linear.sum()
    share = lin / lin.groupby("channel").transform("sum")
    camp = spend.groupby(["channel", "campaign"]).agg(spend=("spend", "sum"), impressions=("impressions", "sum"), clicks=("clicks", "sum"))
    camp["incremental_orders"] = share.reindex(camp.index) * cal.calibrated_orders.reindex(camp.index.get_level_values(0)).to_numpy()
    camp["incremental_roas"] = camp.incremental_orders * aov / camp.spend
    camp = camp.reset_index()

    # --- how much do our own choices move the answer? ---
    sens = pd.DataFrame({
        "markov, 30d click / 7d view (used)": models.markov_order1,
        "markov, clicks only": mta.markov(mta.build_journeys(t, o, clicks_only=True)),
        "markov, 7d click / 1d view": mta.markov(mta.build_journeys(t, o, 7, 1)),
        "markov, 60d click / 30d view": mta.markov(mta.build_journeys(t, o, 60, 30))})
    sens = sens / sens.sum() * 100

    # --- scoring against the simulation's hidden truth. A real business never has this. ---
    truth = pd.read_csv(mta.DATA / "ground_truth_SIMULATION_ONLY.csv").set_index("channel").iloc[:, 0]
    true = truth[mta.MARKETING] * rate
    ev = models.loc[mta.MARKETING].copy(); ev["platform_claims"] = claims; ev["calibrated"] = cal.calibrated_orders
    score = pd.DataFrame(dict(total_credited_to_marketing=ev.sum(), total_error_orders=ev.sub(true, axis=0).abs().sum()))
    ev["TRUE"] = true
    return dict(qa=pd.DataFrame(qa, columns=["check", "count"]), models=models, markov_ci=ci, base=base, agreement=agreement,
                scorecard=sc, lift=lift, paths=paths, path_stats=path_stats, campaigns=camp, sensitivity=sens, coef=coef,
                evaluation=ev, score=score, aov=aov, breakeven=breakeven, true_total=truth["ALL_MARKETING_OFF"] * rate,
                completed=len(good), claims=claims)


def write(r):
    OUT.mkdir(exist_ok=True)
    s = r["scorecard"]
    summary = pd.DataFrame([
        ("Completed orders", r["completed"]), ("Orders the ad platforms claim between them", int(r["claims"].sum())),
        ("Incremental orders from marketing (calibrated estimate)", round(s.incremental_orders.sum())),
        ("Media spend", round(s.spend.sum())), ("Average order value", round(r["aov"], 2)),
        (f"Break-even ROAS at {GROSS_MARGIN:.0%} margin", round(r["breakeven"], 2)), ("Attribution model used", r["base"])], columns=["measure", "value"])
    notes = pd.DataFrame({"note": [
        "Velora is fictional and this data is simulated. Spend is scaled to the file, so do not use CPMs or CPCs as benchmarks.",
        "Incremental orders = orders that would not have happened without the channel.",
        "Channels marked 'average multiplier (no test)' have no lift test. They use the average multiplier of the tested channels, which is an assumption.",
        "ROAS here is an average. It does not tell you what the next dollar returns.",
        "Orders without a usable journey are assumed to behave like orders with one."]})
    sheets = {"Summary": summary, "Channel scorecard": s.reset_index(names="channel"),
              "Model comparison": r["models"].reset_index(names="channel"),
              "Campaigns": r["campaigns"],
              "Lift tests": r["lift"].reset_index(), "Top paths": r["paths"], "Path stats": r["path_stats"],
              "Sensitivity (% credit)": r["sensitivity"].reset_index(names="channel"), "Data QA": r["qa"], "Notes": notes}
    with pd.ExcelWriter(OUT / "attribution_report.xlsx", engine="openpyxl") as xl:
        for name, df in sheets.items():
            df.to_excel(xl, sheet_name=name, index=False)
            ws = xl.sheets[name]; ws.freeze_panes = "B2" if df.shape[1] > 2 else "A2"
            for i, c in enumerate(df.columns, 1):
                head = ws.cell(1, i); head.value = str(c).replace("_", " ")
                head.font = Font(bold=True, color="FFFFFF"); head.fill = PatternFill("solid", fgColor="1F3A5F")
                head.alignment = Alignment(wrap_text=True, vertical="center")
                longest = 0
                for row in range(2, len(df) + 2):
                    x = ws.cell(row, i)
                    if isinstance(x.value, float):
                        x.number_format = "0.00" if any(k in str(c) for k in ("roas", "multiplier", "per_1k")) or name in ("Path stats",) else "#,##0"
                        if name == "Summary": x.number_format = "#,##0.00"
                    elif isinstance(x.value, int): x.number_format = "#,##0"
                    else: longest = max(longest, len(str(x.value or "")))
                ws.column_dimensions[get_column_letter(i)].width = min(max(13, longest + 2), 110)
            ws.row_dimensions[1].height = 32
    r["evaluation"].round(1).to_csv(OUT / "method_vs_truth.csv", index_label="channel")
    charts.save_all(r)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30)
    if not (mta.DATA / "touchpoints.csv").exists():
        print("No dataset yet, creating it (about a minute)..."); generate_data.main()
    r = run(); write(r)
    for k in ("qa", "agreement", "scorecard", "sensitivity", "path_stats", "evaluation", "score"):
        print(f"\n== {k}"); print(r[k].round(2).to_string())
    print("\nbase model:", r["base"], "| true orders lost if ALL marketing stopped:", round(r["true_total"]))
