---
title: "Why the angle needs its own distance"
description: "Half a turn gives the same rotated box, and a square has no heading. The Gaussian Wasserstein distance handles both; turn a box past 90 degrees to see it."
lede: "Half a turn gives the same box, and a square has no heading at all. Comparing centre, width, height and angle one by one breaks in both cases."
hero: true
---

{{< seam >}}

{{< col "cols" >}}
<section>

## The distance

RotCert compares two boxes with the Gaussian Wasserstein distance (GWD). Each box is replaced by a normal distribution with the same centre *c*; its spread Σ holds half the width and half the height, turned by the angle.

<p class="formula">GWD² = |<i>c</i>₁ − <i>c</i>₂|² + tr(<i>Σ</i>₁ + <i>Σ</i>₂ − 2(<i>Σ</i>₁<sup>½</sup> <i>Σ</i>₂ <i>Σ</i>₁<sup>½</sup>)<sup>½</sup>)<br><i>Σ</i> = <i>R</i>(<i>θ</i>) diag(<i>w</i>² ⁄ 4, <i>h</i>² ⁄ 4) <i>R</i>(<i>θ</i>)<sup>T</sup></p>

</section>
<section>

## What follows from it

- A box that is only shifted by 5 m has a distance of 5 m.
- A turn by 180° changes nothing, because Σ is the same.
- For a square, Σ is the same in every direction. Any turn gives the distance 0.

RotCert uses the distance as a score that ranks errors. It is not a new training loss for detectors. Comparing the coordinates one by one does not fail in every case either: how well it covers depends on the range of angles.

</section>
{{< /col >}}
