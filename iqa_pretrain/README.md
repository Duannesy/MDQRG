# Stage 1 - NR-IQA pretraining

The no-reference IQA network is pretrained on KADID-10K so that it learns a
generic notion of quality before it is attached to the deblurring generator. Its
encoder is then frozen and reused as the IQA discriminator of the joint training
stage.

The pretrained weights are distributed as `latest.tar` (place it in the
repository root). The training script of this stage is not part of this package;
what is included here is the checkpoint and a script that verifies it.

```bash
python iqa_pretrain/inspect_pretrained_iqa.py --weights latest.tar
python iqa_pretrain/inspect_pretrained_iqa.py --weights latest.tar \
    --images images/test/blur --limit 10
```

The script prints the parameter count of the loaded network and, when `--images`
is given, the mean / std / min / max MOS it predicts for those images.

Note: `latest.tar` stores a two-layer MLP head (`head.0`, `head.2`). Pass
`--head mlp` (default) when inspecting it, and `iqa.head: mlp` in the training
config if the pretrained head is to be kept. The released joint-training runs use
`--head linear`, which reuses the pretrained encoder only.

Correlation with human MOS is measured by `iqasrg/eval_iqa.py`.
