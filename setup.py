from setuptools import setup, find_packages

# Read README as the long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="NANO-filter",  # Package name
    version="1.0.0",  # Version
    license="MIT",
    author="Wenhan Cao",
    author_email="wenhan_cao@outlook.com",
    description="Nonlinear Bayesian Filtering with Natural Gradient Gaussian Approximation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),  # Automatically discover packages
    install_requires=[
        "autograd>=1.6,<2.0",
        "dataclasses_json>=0.6,<1.0",
        "einops>=0.6,<1.0",
        "filterpy>=1.4.5,<2.0",
        "matplotlib>=3.6,<4.0",
        "numpy>=1.23,<2.0",
        "pandas>=1.5,<3.0",
        "hydra-core>=1.3,<2.0",
        "scipy>=1.10,<2.0",
        "seaborn>=0.12,<1.0",
        "tqdm>=4.64,<5.0",
    ],  # Installation dependencies
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",  # Replace with your license if needed
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",  # Required Python version
)
