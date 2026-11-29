# Manifest

`test_split_manifest.csv` lists the 1,149 held-out image–mask pairs used for
every reported test number (294 ACDC, 116 BUSI, 150 Kvasir-SEG, 589 LGG-MRI),
with the MD5 digest of both files:

```
dataset,split,image,mask,image_md5,mask_md5
```

The digests are the ones used by the preparation pipeline for de-duplication, so
this file lets a reader check that no test image also appears in training after a
re-download or a re-extraction.

The full manifests (training, validation and test, with the subject identifier of
every sample) are written by `code/segmentation/prepare_datasets_v3.py` next to the
prepared dataset; they are not redistributed here because the raw benchmarks are
public but not ours to redistribute. Running

```bash
python code/segmentation/prepare_all.py --out /data/umag
```

regenerates them deterministically for the same raw archives.
