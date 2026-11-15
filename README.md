# Wide and Deep Neural Networks

A collection of TensorFlow/Keras notebooks exploring neural-network architectures, model depth, and tabular/image classification and regression experiments.

## Repository structure

```text
.
├── assets/
│   └── figures/                 # Images exported from notebook outputs
├── data/
│   └── CarPrice_Assignment.csv  # Dataset used by the car-price notebook
├── notebooks/
│   ├── cifar10/
│   │   └── cifar10_classification.ipynb
│   ├── car-price/
│   │   └── car_price_prediction.ipynb
│   └── wide-and-deep/
│       └── wide_and_deep_nn.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## Notebooks

| Notebook | Description | Data |
|---|---|---|
| [Wide & Deep Neural Network](notebooks/wide-and-deep/wide_and_deep_nn.ipynb) | California Housing regression; compares a wide-and-deep model with a deep network | Loaded with scikit-learn |
| [Car Price Prediction](notebooks/car-price/car_price_prediction.ipynb) | Exploratory analysis and Keras regression experiments for car prices | [CarPrice_Assignment.csv](data/CarPrice_Assignment.csv) |
| [CIFAR-10 Classification](notebooks/cifar10/cifar10_classification.ipynb) | Image classification, hyperparameter tuning, and a wide-and-deep experiment | Loaded with Keras |

## Setup

Use Python 3.10 or 3.11 in a virtual environment, then install the dependencies:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter lab
```

Open the notebooks under `notebooks/`. The car-price notebook reads its CSV from `../data/CarPrice_Assignment.csv`, relative to its own directory.

## Notes

- Notebook outputs are retained to preserve the original experiments and results.
- The CIFAR-10 and car-price notebooks are kept in separate project folders because they cover distinct datasets and experiments.
- Model checkpoints, local environments, and generated tuning runs are excluded from version control.
