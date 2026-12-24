---
title: "Distance between rotated boxes"
description: "Gaussian Wasserstein distance between rotated boxes: unchanged by half a turn, and independent of the rotation of a square."
lede: "Half a turn leaves a rotated box unchanged, and a square has no heading. The Gaussian Wasserstein distance respects both symmetries."
hero: true
---

{{< seam >}}

{{< col "cols" >}}
<section>

## Definition

RotCert compares two boxes with the Gaussian Wasserstein distance (GWD). Each box is replaced by a normal distribution with the same centre *c*; its covariance Σ is given by half the width and half the height, rotated by the angle.

<p class="formula">GWD² = |<i>c</i>₁ − <i>c</i>₂|² + tr(<i>Σ</i>₁ + <i>Σ</i>₂ − 2(<i>Σ</i>₁<sup>½</sup> <i>Σ</i>₂ <i>Σ</i>₁<sup>½</sup>)<sup>½</sup>)<br><i>Σ</i> = <i>R</i>(<i>θ</i>) diag(<i>w</i>² ⁄ 4, <i>h</i>² ⁄ 4) <i>R</i>(<i>θ</i>)<sup>T</sup></p>

</section>
<section>

## Properties

- A shift of 5 m gives a distance of 5 m.
- A rotation by 180° leaves Σ, and therefore the distance, unchanged.
- For a square, Σ is the same in every direction, so a rotation gives the distance 0.

RotCert uses the distance as the conformal score of a predicted box.

</section>
{{< /col >}}
