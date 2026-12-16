# CoLoss

## Datasets

Download `datasets_coloss.zip` (268 MB, about 940 MB unpacked) from [Google Drive](https://drive.google.com/file/d/18ESMLBfqUAkqFPot45uvuu4AvBj8q4r9/view?usp=sharing) into the repository root, then run:

```bash
unzip datasets_coloss.zip
mv datasets_coloss dataset
cd dataset
ln -s MTSF/* .
ln -s IMTSF imtsf-apn
```

The two `ln` commands create the paths that the MTSF and IMTSF scripts read by default.

| Folder | Task | Datasets |
|---|---|---|
| `MTSF` | Multivariate forecasting | ETTh1, ETTh2, ETTm1, ETTm2, ECL, Traffic, Weather, Solar, PEMS03, PEMS04, PEMS07, PEMS08, Exchange |
| `IMTSF` | Irregular forecasting | P12, HumanActivity, USHCN, Seabirds |
| `Imputation` | Imputation | ETTh1, ETTh2, ETTm1, ETTm2, ECL, Traffic, Weather, BeijingAir, ItalyAir, PhysioNet2012 |
| `GMTSF` | Graph-structured forecasting | LBNL, BTS-Lite (Sites A, B, C), Mortar-Lite (bldg6, bldg8, bldg40) |
