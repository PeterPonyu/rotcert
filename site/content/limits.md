---
title: "Assumptions and scope"
description: "Assumptions of the RotCert certificates: dependence between scenes, classes without a recall certificate, size of the sets, and matched objects."
lede: "Conditions of the two certificates and scope of the results."
---

{{< col "limits" >}}
<section>

## Dependence between scenes

DOTA images are cut into overlapping tiles, which makes scenes dependent. The coverage on DOTA is about 1 to 1.2 points below 0.90. The article calibrates by source scene.

</section>
<section>

## Classes without a recall certificate

At β = 0.20 and δ = 0.05, most classes with few images have no recall certificate, and neither has the single class of HRSC2016-MS.

</section>
<section>

## Size of the sets

At equal coverage, the sets are more compact on DIOR-R, about equal on DOTA-v1.0 and larger on HRSC2016-MS. The eight Holm-adjusted tests of these ratios are descriptive.

</section>
<section>

## Repeated splits

The DIOR-R detectors were trained once. The repeats draw new splits for the calibration.

</section>
<section>

## Detectors

RotCert uses the boxes of a trained detector and leaves its training unchanged. Detector scores can differ from those of the original papers.

</section>
<section>

## Matched objects

The location certificate refers to objects that the detector has found. False alarms are not part of the certificates.

</section>
{{< /col >}}
