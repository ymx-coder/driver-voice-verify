"""Small synthetic feature tensor contract regression tests."""

import pytest
import torch

from driver_voice_verify.audio.features import spec_augment


@pytest.mark.parametrize("shape", [(2, 4, 5), (4, 5, 2)])
def test_spec_augment_rejects_multiple_channels(shape):
    with pytest.raises(ValueError, match="形状"):
        spec_augment(torch.zeros(shape), noise_std=0)


@pytest.mark.parametrize("dtype", [torch.int16, torch.bool, torch.complex64])
def test_spec_augment_rejects_nonreal_floating_inputs(dtype):
    with pytest.raises(ValueError, match="浮点"):
        spec_augment(torch.zeros((4, 5), dtype=dtype), noise_std=0)


def test_spec_augment_reports_nonfinite_generated_features():
    values = torch.full((2, 2), torch.finfo(torch.float16).max, dtype=torch.float16)
    with pytest.raises(ValueError, match="有限"):
        spec_augment(
            values,
            noise_std=64,
            num_freq_masks=0,
            num_time_masks=0,
            generator=torch.Generator().manual_seed(0),
        )


@pytest.mark.parametrize("shape", [(4, 5), (1, 4, 5)])
def test_spec_augment_valid_shapes_dtype_and_source_preservation(shape):
    source = torch.ones(shape, dtype=torch.float32)
    initial = source.clone()
    output = spec_augment(source, generator=torch.Generator().manual_seed(42))
    assert output.shape == source.shape
    assert output.dtype == source.dtype
    assert torch.isfinite(output).all()
    assert torch.equal(source, initial)
