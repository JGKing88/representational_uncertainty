from setuptools import setup, find_packages

setup(
    name="repr_uncertainty",
    version="0.1.0",
    description="Representational uncertainty: studying how perturbations to transformer residual streams affect output entropy and trajectory curvature",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch",
        "numpy",
        "scipy",
        "matplotlib",
        "tqdm",
        "transformer_lens",
        "transformers",
        "datasets",
        "huggingface_hub",
        "pyyaml",
    ],
)
