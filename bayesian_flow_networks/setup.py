from setuptools import find_packages, setup


setup(
    name="torch_bfn",
    version="0.1.0",
    description="Bayesian Flow Networks with SMC inpainting and OOD detection",
    author="Niclas Flehmig",
    license="Apache-2.0",
    python_requires=">=3.10",
    packages=find_packages(include=["torch_bfn", "torch_bfn.*"]),
    install_requires=[
        "beartype",
        "einops>=0.4",
        "matplotlib",
        "numpy",
        "pyyaml",
        "scikit-learn",
        "torch>=1.6",
        "torchtyping",
        "torchvision",
    ],
)
