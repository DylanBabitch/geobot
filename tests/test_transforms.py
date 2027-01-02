import torch
from PIL import Image
from ml.data.transforms import create_train_transforms, create_eval_transforms


def test_rgb():
    for fn in (create_train_transforms, create_eval_transforms):
        transform = fn(size=(32, 48), resize="cover", crop="center")
        im = Image.new("L", (48, 24))
        x = transform(im)
        assert (
            x.shape == (3, 32, 48) and x.dtype == torch.float32 and x.isfinite().all()
        )
        assert torch.equal(x, transform(im))
