"""Step 2a - Study real priority and routing patterns in the UCI incident log.

The answers become the rules of the synthetic generator (Step 3) and go into
the Week 3 report. Output is printed and saved to reports/uci_stats.txt.
"""
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent

log = pd.read_csv(ROOT / "data/raw/uci/incident_event_log.csv", low_memory=False)

# The log has many rows per incident (one per update). Keep the latest row of each.
incidents = log.sort_values(["number", "sys_mod_count"]).drop_duplicates("number", keep="last")

lines = [f"{len(incidents):,} incidents ({len(log):,} event rows)", ""]

# 1) How common is each priority?
lines += ["1) Priority share", incidents["priority"].value_counts(normalize=True).round(3).to_string(), ""]

# 2) How do impact and urgency combine into priority?
lines += ["2) Impact x urgency -> priority",
          pd.crosstab([incidents["impact"], incidents["urgency"]], incidents["priority"]).to_string(), ""]

# 3) What share of incidents were reassigned at least once?
reassigned = (incidents["reassignment_count"] > 0).mean()
lines += [f"3) Reassigned at least once: {reassigned:.1%}",
          f"   Mean reassignments: {incidents['reassignment_count'].mean():.2f}", ""]

# Extra: how concentrated is routing?
top_groups = incidents["assignment_group"].value_counts(normalize=True).head(10).round(3)
lines += ["Top 10 assignment groups (share of incidents)", top_groups.to_string()]

text = "\n".join(lines)
print(text)
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/uci_stats.txt").write_text(text, encoding="utf-8")
print("\nSaved reports/uci_stats.txt")
