import pytest
from ml.data.dataset import OSV5MDataset
from ml.data.loader import create_dataloader


@pytest.mark.parametrize("workers", [0, 2])
def test_pass(images, tmp_path, workers):
    ds = OSV5MDataset(images, tmp_path)

    def run(shuffle):
        batches = list(create_dataloader(ds, 2, workers, shuffle, 42, pin_memory=False))
        assert len(batches[-1]["image_id"]) == 1
        for b in batches:
            assert b["image_id"] == b["country"]
            assert (
                b["latitude"].tolist()
                == b["longitude"].tolist()
                == [ord(k) - 97 for k in b["image_id"]]
            )
        return sum([b["image_id"] for b in batches], [])

    assert run(False) == list("abcde")
    ordered = run(True)
    assert sorted(ordered) == list("abcde") and ordered == run(True)
