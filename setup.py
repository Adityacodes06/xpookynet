from setuptools import setup, find_packages

setup(
    name="xpookynet",
    version="1.0.0",
    description="XpookyNet: Quantum Entanglement Detection and Analysis via CNNs",
    author="Quantum Machine Learning Group",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "tensorflow>=2.15.0",
        "qiskit>=1.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
    ],
)
