import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model

# project imports
sys.path.insert(0, "/Users/vartikasrivastava/Documents/xpookynet")
from configs.config import MODELS_DIR, BATCH_SIZE, EPOCHS, EARLY_STOPPING_PATIENCE
from src.data.dataset import make_tf_dataset
from src.models.xpookynet import build_xpookynet_regressor, compile_regressor
from src.models.xpookynet_extended import build_xpookynet_extended_regressor
from src.models.callbacks import get_training_callbacks

def train_eof_regressor(
    dataset: dict, 
    model_name: str = 'xpookynet', 
    epochs: int = EPOCHS, 
    batch_size: int = BATCH_SIZE
) -> tuple:
    """
    Trains a regression model to predict the Entanglement of Formation (EoF).
    Per the implementation plan, we filter the dataset to train ONLY on entangled states (EoF > 0)
    for meaningful regression.
    
    Args:
        dataset: Dict containing 'X_train', 'X_val', 'eof_train', 'eof_val'.
        model_name: 'xpookynet' or 'xpookynet_extended'.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        
    Returns:
        tuple: (trained_model, history)
    """
    # Verify that eof_train and eof_val are in the dataset
    if 'eof_train' not in dataset or 'eof_val' not in dataset:
        raise ValueError("Dataset dictionary must contain 'eof_train' and 'eof_val' for regression task.")
        
    eof_train = dataset['eof_train']
    eof_val = dataset['eof_val']
    
    # Filter to only entangled states (EoF > 0)
    train_mask = eof_train > 1e-4
    X_train_filtered = dataset['X_train'][train_mask]
    y_train_filtered = eof_train[train_mask]
    
    val_mask = eof_val > 1e-4
    X_val_filtered = dataset['X_val'][val_mask]
    y_val_filtered = eof_val[val_mask]
    
    input_shape = X_train_filtered.shape[1:]
    print(f"Regression training set: filtered from {len(eof_train)} down to {len(y_train_filtered)} entangled states.")
    print(f"Regression validation set: filtered from {len(eof_val)} down to {len(y_val_filtered)} entangled states.")
    
    # Build model
    if model_name == 'xpookynet':
        model = build_xpookynet_regressor(input_shape)
    elif model_name == 'xpookynet_extended':
        model = build_xpookynet_extended_regressor(input_shape)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
        
    compile_regressor(model)
    
    # Create TF datasets
    train_ds = make_tf_dataset(X_train_filtered, y_train_filtered, batch_size=batch_size, shuffle=True)
    val_ds = make_tf_dataset(X_val_filtered, y_val_filtered, batch_size=batch_size, shuffle=False)
    
    # Callbacks
    save_path = os.path.join(MODELS_DIR, f"{model_name}_eof_regressor.keras")
    callbacks = get_training_callbacks(save_path, patience=EARLY_STOPPING_PATIENCE)
    
    # Train
    print(f"Starting EoF regression training for {model_name}...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history
