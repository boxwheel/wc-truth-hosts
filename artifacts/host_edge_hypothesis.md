# Hypothesis: Host Advantage Faded After 2002

The famous World Cup host-nation boost is mostly a pre-2002 pattern: if measured as
each host team's match win-rate gap against the same-tournament non-host field, then
the 2002-2022 era should be near zero rather than a continuation of the older large
positive gap.

Decision rule: GREEN if the 2002-2022 mean per-tournament host win-rate gap is below
+10 percentage points and a 2010-2022 sensitivity check is not positive; AMBER if the
modern gap is modest but sensitive to the era boundary; REFUTED if the modern gap is
still large and positive.

Evidence plan: use Kaggle `piterfm/fifa-football-world-cup`, derive one row per team
appearance from `matches_1930_2022.csv`, mark host teams from the `Host` field
with an explicit 1974 Germany/West Germany normalization, and compare host win rate
to non-host win rate within the same tournament before averaging tournament gaps by
era. Report tournament count, host-match count, bootstrap uncertainty, and the
2010-2022 sensitivity check.
