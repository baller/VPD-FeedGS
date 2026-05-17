# VPD-FeedGS

Clean extraction of the current simplified feed-forward Gaussian training path from
`GPS_plus`.

## Pipeline

```text
DA3 frozen prior
-> ScaleAlignmentMLP
-> GSRegresser
-> depth-to-world point cloud
-> Gaussian rasterization
-> L1/SSIM + scale regularization + 3D chamfer
```

This project intentionally excludes the original GPS+ train/test entrypoints,
historical experiments, LightGlue, and the older PAG-Splat GRU/warping/GaussianDecoder
prototype.

## Layout

```text
config/                 default training config
data/                   dataset loaders
src/train.py            training entrypoint
src/vpd_feedgs/         method implementation
src/third_party/        copied renderer and gaussian-splatting sources
tests/smoke_test.py     import/config smoke test
```

## Run

```bash
python src/train.py --config config/vpd_feedgs.yaml
```

Depth Anything 3 must be importable as `depth_anything_3`, and the Gaussian
rasterizer dependency `diff_gaussian_rasterization` must be installed for actual
training/rendering.
