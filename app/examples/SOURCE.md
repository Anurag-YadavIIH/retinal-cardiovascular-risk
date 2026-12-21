# Example images

Three photos from the JSIEC "1000 fundus images with 39 categories" dataset (Joint Shantou International Eye Centre, Zenodo record 3477553, open licence). None are from ODIR-5K, and none were used for training.

| File | JSIEC class | Score in the external test (raw) |
| --- | --- | --- |
| jsiec_normal.jpg | 0.0.Normal | 0.022 |
| jsiec_severe_hypertensive_retinopathy.jpg | 11.Severe hypertensive retinopathy | 0.833 |
| jsiec_crvo.jpg | 2.1.CRVO | 0.809 |

Each is the image whose score is closest to the median of its class in `scripts/external_jsiec.py`, so they are typical rather than hand-picked. The CRVO photo shows that the model also reacts to retinal vein occlusion.
