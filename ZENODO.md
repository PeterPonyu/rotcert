# Archives

| Version | Date | DOI | Contents |
| --- | --- | --- | --- |
| 0.3.0 | 6 October 2026 | [10.5281/zenodo.23184005](https://doi.org/10.5281/zenodo.23184005) | package, analysis programs and aggregate results of the article, results of version 0.2.0 |
| 0.2.0 | 31 August 2026 | [10.5281/zenodo.22211671](https://doi.org/10.5281/zenodo.22211671) | earlier version with its results |
| all | | [10.5281/zenodo.21392292](https://doi.org/10.5281/zenodo.21392292) | all versions |

To restore the archive of version 0.3.0, download its numbered parts and `SHA256SUMS.txt`, then run:

```bash
cat rotcert-0.3.0.tar.gz.part* > rotcert-0.3.0.tar.gz
sha256sum -c SHA256SUMS.txt
tar -xzf rotcert-0.3.0.tar.gz
```

The evaluated models are in a separate [collection](https://huggingface.co/PeterPonyu/rotcert-models) at
[revision a6303b7](https://huggingface.co/PeterPonyu/rotcert-models/tree/a6303b7ab4effbe6cdde6757bd350bb9e5a802d7).
