# A Large-Scale Study on Unsupervised Spatiotemporal Representation Learning
[Christoph Feichtenhofer](http://feichtenhofer.github.io/), [Haoqi Fan](https://haoqifan.github.io/), [Bo Xiong](https://www.cs.utexas.edu/~bxiong/), [Ross Girshick](http://www.cs.berkeley.edu/~rbg/), [Kaiming He](http://kaiminghe.com/)
<br/>
In CVPR, 2021. [[Paper](https://arxiv.org/abs/2104.14558)]
<br/>
<div align="center">
  <img src="http://feichtenhofer.github.io/pubs/videomoco_concept2.png" width="500px">
</div>
<br/>


## Kinetics 400 and 600

| method | &rho;| architecture | size |  frames x sampling |  pretrain data | K400-linear |  UCF101-split1  | AVA  | SSv2  | model | config |
| ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| MoCo | 2 | Slow-only | R50 | 8 x 8 | Kinetics-400 | 66.6 | 91.3  | 19.7 | 52.7 | [`link`](https://dl.fbaipublicfiles.com/pyslowfast/videomoco_models/MoCo_SlowR50_8x8_T2_epoch_00200.pyth) | contrastive_ssl/MoCo_SlowR50_8x8 |
| BYOL | 2 | Slow-only | R50 | 8 x 8 | Kinetics-400 | 67.4 | 94.0  | 22.8 | 54.4 | [`link`](https://dl.fbaipublicfiles.com/pyslowfast/videomoco_models/BYOL_SlowR50_8x8_T2_epoch_00200.pyth) | contrastive_ssl/BYOL_SlowR50_8x8 |
| SimCLR | 2 | Slow-only | R50 | 8 x 8 | Kinetics-400 | 61.5 | 88.3  | 17.5 | 51.4 | [`link`](https://dl.fbaipublicfiles.com/pyslowfast/videomoco_models/SimCLR_SlowR50_8x8_T2_epoch_00200.pyth) | contrastive_ssl/SimCLR_SlowR50_8x8 |
| SwAV | 2 | Slow-only | R50 | 8 x 8 | Kinetics-400 |  62.6 | 90.2  | 19.2 | 52.5| [`link`](https://dl.fbaipublicfiles.com/pyslowfast/videomoco_models/SwAV_SlowR50_8x8_T2_epoch_00200.pyth) | contrastive_ssl/SwAV_SlowR50_8x8 |
| MoCo | 4 | Slow-only | R50 | 8 x 8 | Kinetics-400 | 71.0 | 94.5  | 21.9 | 54.0 |  [`link`](https://dl.fbaipublicfiles.com/pyslowfast/videomoco_models/MoCo_SlowR50_8x8_T4_epoch_00200.pyth) | contrastive_ssl/MoCo_SlowR50_8x8 |
| BYOL | 4 | Slow-only | R50 | 8 x 8 | Kinetics-400 | 70.1 | 94.7 | xx | xx | [`link`](https://dl.fbaipublicfiles.com/pyslowfast/videomoco_models/BYOL_SlowR50_8x8_T4_epoch_00200.pyth) | contrastive_ssl/BYOL_SlowR50_8x8 |
| BYOL | 4 | Slow-only | R50 | 16 x 4 | Kinetics-400 | 71.1 | 95.4  | xx | xx | [`link`](https://dl.fbaipublicfiles.com/pyslowfast/videomoco_models/BYOL_SlowR50_16x4_T4_epoch_00200.pyth) | contrastive_ssl/BYOL_SlowR50_8x8 |


## Getting started
To use self-supervised learning techniques please refer to the configs under `configs/contrastive_ssl`, or see the [MODEL_ZOO.md](https://github.com/facebookresearch/SlowFast/blob/master/MODEL_ZOO.md) for pre-trained models. See [paper](https://arxiv.org/abs/2104.14558) for details. For example, the command

```
python tools/run_net.py \
  --cfg configs/contrastive_ssl/MoCo_SlowR50_8x8.yaml \
  DATA.PATH_TO_DATA_DIR path_to_your_dataset
```

should train a MoCo R50 Slow-only model with 8x8 sampling on your dataset.


## Reading self-supervised metrics

For the MoCo example above, `Train/Top1_err` and `Train/Top5_err` measure
how often the model misses the positive key. [MoCo](../../slowfast/models/contrastive.py)
puts its score in column zero, followed by scores for negatives from the
queue. The [training loop](../../tools/train_net.py) uses zero as the target
index for each row. A positive key ranked second counts as a top-1 error
but a top-5 hit. Both errors are percentages.

BYOL, SwAV and SimCLR return placeholder logits with the first column
highest. Their training top-k errors can stay at zero even when the
representation is poor. Use the training loss to monitor optimization.

To assess the representation, enable `CONTRASTIVE.KNN_ON` and provide
labeled training and validation splits. At evaluation time, the nearest
training examples vote for their classes, weighted by similarity. The
validation errors (`Val/Top1_err` and `Val/Top5_err`) compare the resulting
class ranking with the validation label. These metrics use labels even
though the contrastive training objective does not.

## Reference
If you find this useful for your research, please consider citing the paper using the following BibTeX entry.
```BibTeX
@inproceedings{videossl2021,
  Author    = {Christoph Feichtenhofer, Haoqi Fan, Bo Xiong, Ross Girshick, Kaiming He},
  Title     = {A Large-Scale Study on Unsupervised Spatiotemporal Representation Learning},
  Booktitle = {CVPR},
  Year      = {2021}}
```
