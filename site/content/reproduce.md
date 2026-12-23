---
title: "Code and citation"
description: "Install RotCert, download the archives and the evaluated models, and cite the article in Pattern Recognition and the software."
lede: "The package computes the distance, the two certificates and their readings from the boxes of any detector. It needs NumPy, SciPy and Shapely, and no graphics card."
---

{{< col "cols" >}}
<section>

## Install and test

<div class="code"><button type="button" class="copy" data-copy="cmd">Copy</button><pre id="cmd" tabindex="0" aria-label="Commands"><code>git clone https://github.com/PeterPonyu/rotcert.git
cd rotcert
python -m pip install -e '.[test]'
python -m pytest tests -q</code></pre></div>

One list of distances per source scene gives a radius:

<div class="code"><button type="button" class="copy" data-copy="py">Copy</button><pre id="py" tabindex="0" aria-label="Python example"><code>from rotcert.scene import hcp_threshold
q = hcp_threshold([[0.2, 0.4], [0.3], [0.1, 0.5]], alpha=0.1)
# too few scenes: the result is infinity, not a radius</code></pre></div>

</section>
<section>

## The steps

1. Take the boxes of a trained detector as they are.
2. Match them to the true boxes at a rotated IoU of at least 0.5.
3. Split by scene, never by tile.
4. Set one radius per class from the distances ([location](../g1/)).
5. Test the share of missed objects ([recall](../g2/)), or refuse.

</section>
{{< /col >}}

{{< col "cols" >}}
<section id="files">

## Archives and models

<dl class="facts">
<dt>Version 0.3.0</dt><dd><a href="https://doi.org/10.5281/zenodo.23184005">doi:10.5281/zenodo.23184005</a><br>Package, analysis programs and reported aggregates of the article, and the records behind the numbers of this site.</dd>
<dt>Version 0.2.0</dt><dd><a href="https://doi.org/10.5281/zenodo.22211671">doi:10.5281/zenodo.22211671</a><br>The software of the first analysis.</dd>
<dt>All versions</dt><dd><a href="https://doi.org/10.5281/zenodo.21392292">doi:10.5281/zenodo.21392292</a></dd>
<dt>Models</dt><dd><a href="https://huggingface.co/PeterPonyu/rotcert-models">huggingface.co/PeterPonyu/rotcert-models</a><br>Five evaluated detectors: four for DIOR-R, one for CODrone.</dd>
<dt>Code</dt><dd><a href="https://github.com/PeterPonyu/rotcert">github.com/PeterPonyu/rotcert</a>, MIT licence. Text and figures of this site: CC BY 4.0.</dd>
</dl>

</section>
<section id="cite">

## Citation

<div class="code"><button type="button" class="copy" data-copy="bib">Copy</button><pre id="bib" tabindex="0" aria-label="BibTeX of the article"><code>@article{fu_2027_rotcert,
  author  = {Fu, Zeyu},
  title   = {Angle-aware conformal certification for oriented
             object detection in optical aerial imagery},
  journal = {Pattern Recognition},
  volume  = {186},
  pages   = {115454},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.115454}
}</code></pre></div>

<div class="code"><button type="button" class="copy" data-copy="bibs">Copy</button><pre id="bibs" tabindex="0" aria-label="BibTeX of the software"><code>@software{fu_rotcert_2026,
  author  = {Fu, Zeyu},
  title   = {rotcert: angle-aware conformal certification
             for oriented object detection},
  version = {0.3.0},
  year    = {2026},
  doi     = {10.5281/zenodo.23184005}
}</code></pre></div>

</section>
{{< /col >}}

{{< col >}}
## Related work

Conformal methods for upright boxes (Andéol, Timans, Ries and others) do not deal with a heading that repeats after half a turn. Dense and circular angle codes (CSL, DCL) change how a detector writes the angle; they give no certificate. GWD was introduced by Yang and others as a training loss; here it only ranks errors. EAV-DETR is complementary: it groups by pose and belongs to one detector.
{{< /col >}}
