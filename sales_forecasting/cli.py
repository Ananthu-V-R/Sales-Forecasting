#!/usr/bin/env python3
"""
Sales Forecasting CLI

Professional command-line interface for the sales forecasting toolkit.
"""

import sys
from pathlib import Path
from typing import List, Optional

import click
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from .datasets import load_csv, validate_schema, prepare_m5, kaggle_download_m5
from .models import (
    build_feature_matrix,
    time_train_test_split,
    LGBMRegressorTS,
    LinearLagModel,
    NaiveLastValueModel,
    evaluate_predictions,
    recursive_forecast_linear,
    recursive_forecast_naive,
    load_model_any,
)
from .utils import Config, setup_logging

console = Console()


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.option("--config", "-c", type=click.Path(exists=True), help="Path to config file")
@click.pass_context
def cli(ctx, verbose, config):
    """Sales Forecasting Toolkit - Professional forecasting with M5 dataset."""
    ctx.ensure_object(dict)
    
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    logger = setup_logging(level=log_level)
    ctx.obj["logger"] = logger
    
    # Load config
    if config:
        ctx.obj["config"] = Config.from_yaml(config)
    else:
        ctx.obj["config"] = Config()
    
    logger.info("Sales Forecasting Toolkit initialized")


@cli.command()
@click.option("--raw-dir", default="data/m5/raw", help="Directory with M5 raw files")
@click.option("--output", default="data/m5_store.csv", help="Output CSV path")
@click.option("--level", default="store", type=click.Choice(["store", "item"]), help="Aggregation level")
@click.option("--auto-download", is_flag=True, help="Auto-download from Kaggle if files missing")
@click.pass_context
def prepare_dataset(ctx, raw_dir, output, level, auto_download):
    """Prepare M5 dataset for forecasting."""
    logger = ctx.obj["logger"]
    
    try:
        console.print("Preparing dataset...")
        raw_path = Path(raw_dir)
        if auto_download and not raw_path.exists():
            logger.info("Attempting Kaggle download...")
            kaggle_download_m5(raw_path)
        
        out_path = prepare_m5(raw_path, output_csv=output, level=level)
        
        console.print(f"[green]Dataset prepared successfully![/green]")
        console.print(f"[green]Dataset saved to: {out_path}[/green]")
        
    except Exception as e:
        console.print(f"[red]Dataset preparation failed![/red]")
        logger.error(f"Error preparing dataset: {e}")
        sys.exit(1)


@cli.command()
@click.option("--data-path", required=True, help="Path to CSV data file")
@click.option("--model-type", default="lightgbm", type=click.Choice(["lightgbm", "linear", "naive"]), help="Model type")
@click.option("--output-dir", default="models/", help="Output directory for trained model")
@click.option("--config", help="Override config file path")
@click.pass_context
def train(ctx, data_path, model_type, output_dir, config):
    """Train a forecasting model."""
    logger = ctx.obj["logger"]
    config = ctx.obj["config"]
    
    # Override model type if specified
    config.model.model_type = model_type
    
    try:
        console.print("Training model...")
        
        # Load and validate data
        console.print("Loading data...")
        df = load_csv(data_path, config.data.time_col, config.data.target_col)
        validate_schema(df, config.data.time_col, config.data.target_col, config.data.group_cols)
        logger.info(f"Loaded {len(df)} rows of data")
        
        # Build features
        console.print("Building features...")
        feat_df = build_feature_matrix(
            df,
            time_col=config.data.time_col,
            target_col=config.data.target_col,
            group_cols=config.data.group_cols,
            include_time_parts=config.features.include_time_parts,
            lags=config.features.lags,
            rolling_windows=config.features.rolling_windows,
            extra_features=config.features.extra_features,
        )
        logger.info(f"Built {len(feat_df.columns)} features")
        
        # Train model
        console.print("Training model...")
        if model_type == "naive":
            model = NaiveLastValueModel(
                target_col=config.data.target_col,
                group_cols=config.data.group_cols,
                time_col=config.data.time_col,
            )
            model.fit(df)
            
            # Evaluate on time split
            df_sorted = df.sort_values(config.data.group_cols + [config.data.time_col])
            train_raw, test_raw = time_train_test_split(df_sorted, config.data.time_col, config.data.test_size)
            preds = model.predict(test_raw)
            metrics = evaluate_predictions(test_raw[config.data.target_col].values, preds)
            
        else:
            train_df, test_df = time_train_test_split(feat_df, config.data.time_col, config.data.test_size)
            feature_cols = [c for c in feat_df.columns if c not in {config.data.time_col, config.data.target_col, *config.data.group_cols}]
            
            if model_type == "lightgbm":
                model = LGBMRegressorTS(
                    feature_cols=feature_cols,
                    target_col=config.data.target_col,
                    group_cols=config.data.group_cols,
                    time_col=config.data.time_col,
                    params=config.model.params,
                )
                model.fit(train_df, test_df)
            else:  # linear
                model = LinearLagModel(
                    feature_cols=feature_cols,
                    target_col=config.data.target_col,
                    group_cols=config.data.group_cols,
                    time_col=config.data.time_col,
                )
                model.fit(train_df)
            
            preds = model.predict(test_df)
            metrics = evaluate_predictions(test_df[config.data.target_col].values, preds)
        
        # Save model
        console.print("Saving model...")
        model.save(output_dir)
        
        # Display results
        console.print("[green]Training completed![/green]")
        
        table = Table(title="Model Performance")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        
        for metric, value in metrics.items():
            table.add_row(metric.upper(), f"{value:.4f}")
        
        console.print(table)
        console.print(f"[green]Model saved to: {output_dir}[/green]")
        
    except Exception as e:
        console.print(f"[red]Training failed![/red]")
        logger.error(f"Error training model: {e}")
        sys.exit(1)


@cli.command()
@click.option("--data-path", required=True, help="Path to CSV data file")
@click.option("--model-dir", required=True, help="Directory with trained model")
@click.option("--horizon", default=30, help="Forecast horizon in periods")
@click.option("--output", default="predictions.csv", help="Output CSV path")
@click.pass_context
def predict(ctx, data_path, model_dir, horizon, output):
    """Generate forecasts using trained model."""
    logger = ctx.obj["logger"]
    config = ctx.obj["config"]
    
    try:
        console.print("Generating predictions...")
        
        # Load data
        console.print("Loading data...")
        df = load_csv(data_path, config.data.time_col, config.data.target_col)
        validate_schema(df, config.data.time_col, config.data.target_col, config.data.group_cols)
        
        # Build features
        console.print("Building features...")
        feat_df = build_feature_matrix(
            df,
            time_col=config.data.time_col,
            target_col=config.data.target_col,
            group_cols=config.data.group_cols,
            include_time_parts=config.features.include_time_parts,
            lags=config.features.lags,
            rolling_windows=config.features.rolling_windows,
            extra_features=config.features.extra_features,
        )
        
        # Load model
        console.print("Loading model...")
        model = load_model_any(model_dir)
        
        # Generate predictions
        console.print("Generating forecasts...")
        if isinstance(model, LinearLagModel):
            preds_df = recursive_forecast_linear(feat_df, model, horizon=horizon)
        else:  # naive
            preds_df = recursive_forecast_naive(df, model, horizon=horizon)
        
        # Save predictions
        console.print("Saving predictions...")
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preds_df.to_csv(out_path, index=False)
        
        console.print("[green]Predictions generated![/green]")
        console.print(f"[green]Predictions saved to: {output}[/green]")
        console.print(f"Generated {len(preds_df)} predictions for {horizon} periods")
        
    except Exception as e:
        console.print(f"[red]Prediction failed![/red]")
        logger.error(f"Error generating predictions: {e}")
        sys.exit(1)


@cli.command()
@click.option("--data-path", required=True, help="Path to CSV data file")
@click.option("--model-dir", required=True, help="Directory with trained model")
@click.pass_context
def evaluate(ctx, data_path, model_dir):
    """Evaluate trained model performance."""
    logger = ctx.obj["logger"]
    config = ctx.obj["config"]
    
    try:
        console.print("Evaluating model...")
        
        # Load data and model
        console.print("Loading data and model...")
        df = load_csv(data_path, config.data.time_col, config.data.target_col)
        validate_schema(df, config.data.time_col, config.data.target_col, config.data.group_cols)
        
        model = load_model_any(model_dir)
        
        # Build features and split
        console.print("Building features...")
        feat_df = build_feature_matrix(
            df,
            time_col=config.data.time_col,
            target_col=config.data.target_col,
            group_cols=config.data.group_cols,
            include_time_parts=config.features.include_time_parts,
            lags=config.features.lags,
            rolling_windows=config.features.rolling_windows,
            extra_features=config.features.extra_features,
        )
        
        train_df, test_df = time_train_test_split(feat_df, config.data.time_col, config.data.test_size)
        
        # Evaluate
        console.print("Evaluating...")
        if isinstance(model, NaiveLastValueModel):
            df_sorted = df.sort_values(config.data.group_cols + [config.data.time_col])
            train_raw, test_raw = time_train_test_split(df_sorted, config.data.time_col, config.data.test_size)
            preds = model.predict(test_raw)
            metrics = evaluate_predictions(test_raw[config.data.target_col].values, preds)
        else:
            preds = model.predict(test_df)
            metrics = evaluate_predictions(test_df[config.data.target_col].values, preds)
        
        # Display results
        console.print("[green]Evaluation completed![/green]")
        
        table = Table(title="Model Evaluation Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        
        for metric, value in metrics.items():
            table.add_row(metric.upper(), f"{value:.4f}")
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[red]Evaluation failed![/red]")
        logger.error(f"Error evaluating model: {e}")
        sys.exit(1)


def main():
    """Main entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
