"""Configuration management for the sales forecasting toolkit."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    time_col: str = "date"
    target_col: str = "sales"
    group_cols: List[str] = field(default_factory=lambda: ["store_id"])
    test_size: float = 0.2
    validation_size: float = 0.1


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""
    include_time_parts: bool = True
    lags: List[int] = field(default_factory=lambda: [1, 7, 14, 28])
    rolling_windows: List[int] = field(default_factory=lambda: [7, 14, 28])
    extra_features: Optional[List[str]] = None


@dataclass
class ModelConfig:
    """Configuration for model training."""
    model_type: str = "lightgbm"  # lightgbm, linear, naive
    params: Dict[str, Any] = field(default_factory=dict)
    num_boost_round: int = 2000
    early_stopping_rounds: int = 100
    verbose_eval: int = 100


@dataclass
class ForecastConfig:
    """Configuration for forecasting."""
    horizon: int = 30
    confidence_intervals: bool = False
    quantiles: List[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    
    # Paths
    data_dir: Path = field(default_factory=lambda: Path("data"))
    models_dir: Path = field(default_factory=lambda: Path("models"))
    output_dir: Path = field(default_factory=lambda: Path("output"))
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Convert nested dicts to config objects
        if 'data' in config_dict:
            config_dict['data'] = DataConfig(**config_dict['data'])
        if 'features' in config_dict:
            config_dict['features'] = FeatureConfig(**config_dict['features'])
        if 'model' in config_dict:
            config_dict['model'] = ModelConfig(**config_dict['model'])
        if 'forecast' in config_dict:
            config_dict['forecast'] = ForecastConfig(**config_dict['forecast'])
        
        return cls(**config_dict)
    
    def to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = {
            'data': self.data.__dict__,
            'features': self.features.__dict__,
            'model': self.model.__dict__,
            'forecast': self.forecast.__dict__,
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)


