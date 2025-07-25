from setuptools import setup, find_packages

setup(
    name="spiking_audio",
    version="0.1.0",
    description="DSP filters with learnable parameters in PyTorch, conceptualised around audio inference with spiking neural networks.",
    author="Leo Auri",
    packages=find_packages(),
    install_requires=[
        "torch",
        "acids-rave",
    ],
)
