import os
import sys
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.utils import to_categorical

# project imports
sys.path.insert(0, "/Users/vartikasrivastava/Documents/xpookynet")
from configs.config import MODELS_DIR, BATCH_SIZE, EPOCHS, EARLY_STOPPING_PATIENCE
from src.data.dataset import make_tf_dataset
from src.models.xpookynet import build_xpookynet_classifier, compile_classifier
from src.models.xpookynet_extended import build_xpookynet_extended_classifier
from src.models.callbacks import get_training_callbacks

def train_binary_classifier(
    dataset: dict, 
    model_name: str = 'xpookynet', 
    epochs: int = EPOCHS, 
    batch_size: int = BATCH_SIZE
) -> tuple:
    """
    Trains a binary classifier for 2-qubit entanglement detection.
    
    Args:
        dataset: Dict containing 'X_train', 'X_val', 'y_train', 'y_val'.
        model_name: 'xpookynet' or 'xpookynet_extended'.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        
    Returns:
        tuple: (trained_model, history)
    """
    X_train, y_train = dataset['X_train'], dataset['y_train']
    X_val, y_val = dataset['X_val'], dataset['y_val']
    
    # Check shape
    input_shape = X_train.shape[1:]
    
    # Convert labels to one-hot encoding for categorical crossentropy
    # or keep as 1D for binary crossentropy. The config and compiler helper 
    # uses binary_crossentropy for 2 classes. If we use binary crossentropy with softmax 2 units,
    # the labels must be one-hot encoded (shape N, 2).
    # Let's ensure they are one-hot encoded:
    if y_train.ndim == 1 or y_train.shape[-1] == 1:
        y_train_cat = to_categorical(y_train, num_classes=2)
        y_val_cat = to_categorical(y_val, num_classes=2)
    else:
        y_train_cat = y_train
        y_val_cat = y_val
        
    # Build model
    if model_name == 'xpookynet':
        model = build_xpookynet_classifier(input_shape, num_classes=2)
    elif model_name == 'xpookynet_extended':
        model = build_xpookynet_extended_classifier(input_shape, num_classes=2)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
        
    compile_classifier(model, num_classes=2)
    
    # Create TF datasets
    train_ds = make_tf_dataset(X_train, y_train_cat, batch_size=batch_size, shuffle=True)
    val_ds = make_tf_dataset(X_val, y_val_cat, batch_size=batch_size, shuffle=False)
    
    # Callbacks
    save_path = os.path.join(MODELS_DIR, f"{model_name}_binary_classifier.keras")
    callbacks = get_training_callbacks(save_path, patience=EARLY_STOPPING_PATIENCE)
    
    # Train
    print(f"Starting binary classification training for {model_name}...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def train_multiclass_classifier(
    dataset: dict, 
    model_name: str = 'xpookynet', 
    num_classes: int = 5,
    epochs: int = EPOCHS, 
    batch_size: int = BATCH_SIZE
) -> tuple:
    """
    Trains a multi-class classifier for 3-qubit entanglement class classification.
    
    Args:
        dataset: Dict containing 'X_train', 'X_val', 'y_train', 'y_val'.
        model_name: 'xpookynet' or 'xpookynet_extended'.
        num_classes: Number of classes (default 5).
        epochs: Number of training epochs.
        batch_size: Training batch size.
        
    Returns:
        tuple: (trained_model, history)
    """
    X_train, y_train = dataset['X_train'], dataset['y_train']
    X_val, y_val = dataset['X_val'], dataset['y_val']
    
    input_shape = X_train.shape[1:]
    
    # One-hot encode labels
    if y_train.ndim == 1 or y_train.shape[-1] == 1:
        y_train_cat = to_categorical(y_train, num_classes=num_classes)
        y_val_cat = to_categorical(y_val, num_classes=num_classes)
    else:
        y_train_cat = y_train
        y_val_cat = y_val
        
    # Build model
    if model_name == 'xpookynet':
        model = build_xpookynet_classifier(input_shape, num_classes=num_classes)
    elif model_name == 'xpookynet_extended':
        model = build_xpookynet_extended_classifier(input_shape, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
        
    compile_classifier(model, num_classes=num_classes)
    
    # Create TF datasets
    train_ds = make_tf_dataset(X_train, y_train_cat, batch_size=batch_size, shuffle=True)
    val_ds = make_tf_dataset(X_val, y_val_cat, batch_size=batch_size, shuffle=False)
    
    # Callbacks
    save_path = os.path.join(MODELS_DIR, f"{model_name}_multiclass_classifier.keras")
    callbacks = get_training_callbacks(save_path, patience=EARLY_STOPPING_PATIENCE)
    
    # Train
    print(f"Starting {num_classes}-class classification training for {model_name}...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history
