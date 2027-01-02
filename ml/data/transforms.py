"""Generic RGB preprocessing for pipeline checks."""

from torchvision import transforms as T


def rgb(image):
    return image if image.mode == "RGB" else image.convert("RGB")


def create_eval_transforms(
    size=(224, 224),
    resize="stretch",
    crop="none",
    interpolation="bilinear",
    mean=(0.5,) * 3,
    std=(0.5,) * 3,
):
    """Stretch or preserve aspect ratio with a centered crop."""
    if (
        resize not in ("stretch", "cover")
        or crop not in ("none", "center")
        or (resize == "cover" and crop == "none")
    ):
        raise ValueError("Cover requires center crop")
    operations = [
        T.Lambda(rgb),
        T.Resize(
            max(size) if resize == "cover" else size, T.InterpolationMode(interpolation)
        ),
    ]
    if crop == "center":
        operations.append(T.CenterCrop(size))
    return T.Compose([*operations, T.ToTensor(), T.Normalize(mean, std)])


def create_train_transforms(augment: bool = False, **kwargs):
    """Opt into mild photometric changes."""
    base = create_eval_transforms(**kwargs)
    return T.Compose([T.ColorJitter(0.1, 0.1), base]) if augment else base
