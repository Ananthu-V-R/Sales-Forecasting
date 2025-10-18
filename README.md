# Sales Forecasting Toolkit

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A professional, production-ready toolkit for sales forecasting featuring the M5 Forecasting dataset, advanced feature engineering, and state-of-the-art machine learning models.

## 🚀 Features

- **M5 Dataset Integration**: Seamless processing of the industry-standard M5 Forecasting dataset
- **Advanced Feature Engineering**: Time-based features, lag variables, rolling statistics
- **Multiple Model Support**: LightGBM, Linear Regression, and Naive baselines
- **Professional CLI**: Clean command-line interface with progress bars and rich output
- **Configuration Management**: YAML-based configuration system
- **Comprehensive Evaluation**: RMSE, MAPE, and other forecasting metrics
- **Production Ready**: Logging, error handling, and model persistence

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- Git

### Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/sales-forecasting.git
cd sales-forecasting

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

## 🎯 Quick Start

### 1. Prepare M5 Dataset
```bash
# Download M5 data manually or use auto-download
sales-forecast prepare-dataset --raw-dir data/m5/raw --output data/m5_store.csv --level store --auto-download
```

### 2. Train a Model
```bash
# Train LightGBM model (recommended)
sales-forecast train --data-path data/m5_store.csv --model-type lightgbm --output-dir models/lgbm

# Train Linear baseline
sales-forecast train --data-path data/m5_store.csv --model-type linear --output-dir models/linear

# Train Naive baseline
sales-forecast train --data-path data/m5_store.csv --model-type naive --output-dir models/naive
```

### 3. Generate Forecasts
```bash
# Generate 30-day forecasts
sales-forecast predict --data-path data/m5_store.csv --model-dir models/lgbm --horizon 30 --output predictions.csv
```

### 4. Evaluate Model
```bash
# Evaluate trained model
sales-forecast evaluate --data-path data/m5_store.csv --model-dir models/lgbm
```

## 📊 Dataset

This toolkit uses the **M5 Forecasting - Accuracy** dataset, the industry standard for hierarchical forecasting research. The dataset includes:

- **10 stores** across 3 states (CA, TX, WI)
- **3,049 products** across 3 categories
- **1,941 days** of daily sales data
- **Hierarchical structure** (store → category → item)
- **External factors** (promotions, prices, events)

### Data Schema
```csv
date,store_id,sales
2011-01-29,CA_1,0
2011-01-30,CA_1,0
2011-01-31,CA_1,0
...
```

## 🏗️ Project Structure

```
sales-forecasting/
├── sales_forecasting/          # Main package
│   ├── datasets/               # Data loading and preprocessing
│   │   ├── data.py            # Core data utilities
│   │   └── m5.py              # M5 dataset processing
│   ├── models/                 # Forecasting models
│   │   ├── baseline.py        # Linear and Naive models
│   │   ├── lightgbm.py        # LightGBM implementation
│   │   └── features.py        # Feature engineering
│   ├── utils/                  # Utilities
│   │   ├── config.py          # Configuration management
│   │   └── logging.py         # Logging setup
│   ├── config/                 # Configuration files
│   │   └── default.yaml       # Default configuration
│   └── cli.py                 # Command-line interface
├── notebooks/                  # Jupyter notebooks
│   └── 01_eda.ipynb          # Exploratory data analysis
├── data/                      # Data directory
├── models/                    # Trained models
├── output/                    # Output files
├── setup.py                   # Package setup
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## ⚙️ Configuration

The toolkit uses YAML configuration files for flexible parameter management:

```yaml
# config/custom.yaml
data:
  time_col: "date"
  target_col: "sales"
  group_cols: ["store_id"]
  test_size: 0.2

features:
  include_time_parts: true
  lags: [1, 7, 14, 28]
  rolling_windows: [7, 14, 28]

model:
  model_type: "lightgbm"
  params:
    learning_rate: 0.05
    num_leaves: 64
    feature_fraction: 0.9

forecast:
  horizon: 30
  confidence_intervals: false
```

Use custom configuration:
```bash
sales-forecast train --data-path data.csv --config config/custom.yaml
```

## 🔧 CLI Reference

### Global Options
- `--verbose, -v`: Enable verbose logging
- `--config, -c`: Path to configuration file

### Commands

#### `prepare-dataset`
Prepare M5 dataset for forecasting.
```bash
sales-forecast prepare-dataset [OPTIONS]
```
- `--raw-dir`: Directory with M5 raw files
- `--output`: Output CSV path
- `--level`: Aggregation level (store/item)
- `--auto-download`: Auto-download from Kaggle

#### `train`
Train a forecasting model.
```bash
sales-forecast train [OPTIONS]
```
- `--data-path`: Path to CSV data file
- `--model-type`: Model type (lightgbm/linear/naive)
- `--output-dir`: Output directory for trained model

#### `predict`
Generate forecasts using trained model.
```bash
sales-forecast predict [OPTIONS]
```
- `--data-path`: Path to CSV data file
- `--model-dir`: Directory with trained model
- `--horizon`: Forecast horizon in periods
- `--output`: Output CSV path

#### `evaluate`
Evaluate trained model performance.
```bash
sales-forecast evaluate [OPTIONS]
```
- `--data-path`: Path to CSV data file
- `--model-dir`: Directory with trained model

## 📈 Model Performance

Typical performance on M5 store-level data:

| Model | RMSE | MAPE | Training Time |
|-------|------|------|---------------|
| LightGBM | ~360 | ~0.15 | ~2 minutes |
| Linear | ~420 | ~0.18 | ~30 seconds |
| Naive | ~450 | ~0.20 | ~5 seconds |

## 🧪 Development

### Running Tests
```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/
```

### Code Quality
```bash
# Format code
black sales_forecasting/

# Lint code
flake8 sales_forecasting/

# Type checking
mypy sales_forecasting/
```

## 📝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [M5 Forecasting Competition](https://www.kaggle.com/c/m5-forecasting-accuracy) for the dataset
- [LightGBM](https://lightgbm.readthedocs.io/) for the gradient boosting framework
- [Rich](https://rich.readthedocs.io/) for beautiful terminal output

## 📞 Support

For questions, issues, or contributions, please:
- Open an issue on GitHub
- Contact: your.email@example.com

---

**Built with ❤️ for the forecasting community**