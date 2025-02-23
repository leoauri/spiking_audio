import torch
import pytest
from spiking_audio import LearnableLPF, LearnableDecayAdd


##########################
# Tests for LearnableLPF #
##########################


def test_lpf_no_noise_initialization():
    """
    Without noise, the alpha parameter should be exactly the expected value.
    For init_alpha=0.5, the logit should be 0, so sigmoid(0)=0.5.
    """
    model = LearnableLPF(num_channels=5, init_alpha=0.5, init_noise=None)
    alphas = torch.sigmoid(model.logit_alpha)
    expected = torch.full((5,), 0.5)
    torch.testing.assert_close(alphas, expected, rtol=1e-06, atol=1e-6)


def test_lpf_with_noise_determinism():
    """
    With a fixed seed and noise, the initialization should be reproducible.
    """
    torch.manual_seed(42)
    model1 = LearnableLPF(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas1 = torch.sigmoid(model1.logit_alpha)

    torch.manual_seed(42)
    model2 = LearnableLPF(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas2 = torch.sigmoid(model2.logit_alpha)

    torch.testing.assert_close(alphas1, alphas2, rtol=1e-06, atol=1e-6)

    # Also ensure they differ from the no-noise baseline.
    baseline = torch.full((5,), 0.5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(alphas1, baseline, rtol=1e-06, atol=1e-6)


def test_lpf_noise_variability():
    """
    With different random seeds, the noisy initializations should differ.
    """
    torch.manual_seed(1)
    model1 = LearnableLPF(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas1 = torch.sigmoid(model1.logit_alpha)

    torch.manual_seed(2)
    model2 = LearnableLPF(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas2 = torch.sigmoid(model2.logit_alpha)

    with pytest.raises(AssertionError):
        torch.testing.assert_close(alphas1, alphas2, rtol=1e-06, atol=1e-6)


##################################
# Tests for LearnableDecayAdd    #
##################################


def test_decayadd_no_noise_initialization():
    """
    For LearnableDecayAdd without noise, the initial alpha should be exactly the expected value.
    """
    model = LearnableDecayAdd(num_channels=5, init_alpha=0.5, init_noise=None)
    alphas = torch.sigmoid(model.logit_alpha)
    expected = torch.full((5,), 0.5)
    torch.testing.assert_close(alphas, expected, rtol=1e-06, atol=1e-6)


def test_decayadd_with_noise_determinism():
    """
    With a fixed seed and noise, the initialization in LearnableDecayAdd should be reproducible.
    """
    torch.manual_seed(42)
    model1 = LearnableDecayAdd(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas1 = torch.sigmoid(model1.logit_alpha)

    torch.manual_seed(42)
    model2 = LearnableDecayAdd(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas2 = torch.sigmoid(model2.logit_alpha)

    torch.testing.assert_close(alphas1, alphas2, rtol=1e-06, atol=1e-06)

    baseline = torch.full((5,), 0.5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(alphas1, baseline, rtol=1e-06, atol=1e-06)


def test_decayadd_noise_variability():
    """
    With different seeds, the noisy initializations in LearnableDecayAdd should differ.
    """
    torch.manual_seed(1)
    model1 = LearnableDecayAdd(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas1 = torch.sigmoid(model1.logit_alpha)

    torch.manual_seed(2)
    model2 = LearnableDecayAdd(num_channels=5, init_alpha=0.5, init_noise=0.1)
    alphas2 = torch.sigmoid(model2.logit_alpha)

    with pytest.raises(AssertionError):
        torch.testing.assert_close(alphas1, alphas2, rtol=1e-06, atol=1e-06)
