---
title: "Results of the first analysis"
description: "Coverage of the location certificates for ten pairs of detector and data set (DIOR-R, DOTA-v1.0, HRSC2016-MS), and all 20 classes of DIOR-R."
lede: "Ten pairs of detector and data set, three data sets, five types of detector. The certificates should cover at least 90 % of the true boxes."
---

{{< first >}}

{{< coverage >}}

{{< col "cols" >}}
<section>

**DIOR-R.** The coverage lies at 0.90 for all four detectors.

**DOTA-v1.0.** In the first two rows the coverage lies about 1 to 1.2 points below 0.90. The images are cut into overlapping tiles, so the scenes are not independent of each other.

</section>
<section>

**HRSC2016-MS.** One class only. The interval runs from the smallest to the largest value of 20 splits.

**Size of the sets.** Compared at equal coverage, the sets are more compact on DIOR-R only. On DOTA-v1.0 the compared sets are about equal, and on HRSC2016-MS the order is reversed.

</section>
{{< /col >}}

{{< col >}}
## The 20 classes of DIOR-R

Every class has a location certificate at α = 0.10. The recall certificate, at β = 0.20 and δ = 0.05, is a separate decision for the same class.
{{< /col >}}

{{< classes >}}
