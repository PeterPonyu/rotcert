---
title: "Limits"
description: "What the certificates of RotCert do not cover: dependent scenes, refused classes, single training runs, and what the method does not claim."
lede: "What the certificates assume, where they are refused, and what does not follow from the results."
---

{{< col "limits" >}}
<section>

## Overlapping tiles in DOTA

DOTA images are cut into overlapping tiles. This breaks the assumption that scenes are independent. In the first analysis, coverage on DOTA lies about 1 to 1.2 points below 0.90.

</section>
<section>

## Refused recall certificates

Most classes with few images are refused at β = 0.20 and δ = 0.05, and the single class of HRSC2016-MS as well. A refusal is a result: the data do not support the statement.

</section>
<section>

## Size of the sets

The sets are not always the smallest. Compared at equal coverage, they are more compact on DIOR-R, about equal on DOTA-v1.0, and larger on HRSC2016-MS. The eight tests of these ratios (Holm) are descriptive, because each rests on one pair of numbers.

</section>
<section>

## One training run per detector

The DIOR-R detectors were trained once. Repeats draw new splits for the calibration; they do not train new detectors.

</section>
<section>

## Detectors are taken as they are

RotCert starts from the boxes that a trained detector gives. It is not a training package, and the scores of the detectors can differ from those of their original papers.

</section>
<section>

## Found objects only

The location certificate speaks about objects that the detector has found. False alarms are outside both certificates.

</section>
{{< /col >}}
