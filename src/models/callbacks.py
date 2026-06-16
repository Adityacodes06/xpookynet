import os
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger

def get_training_callbacks(model_path: str, patience: int = 10) -> list:
    """
    Constructs and returns standard training callbacks for the XpookyNet model.
    
    Includes:
    - EarlyStopping: Stops training when validation loss stops improving.
    - ReduceLROnPlateau: Decays learning rate when validation loss plateaus.
    - ModelCheckpoint: Saves the best model weights during training.
    - CSVLogger: Logs epochs, loss, metrics to a CSV file.
    
    Args:
        model_path: Filepath where the best model should be saved (e.g. 'models/best_model.h5' or 'models/best_model.keras').
        patience: Patience epochs for EarlyStopping.
        
    Returns:
        list: list of Keras callback objects.
    """
    # Create directory if it doesn't exist
    dir_name = os.path.dirname(model_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    # Set CSV logger path
    csv_log_path = os.path.splitext(model_path)[0] + "_history.csv"
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.1,
            patience=patience // 2,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        CSVLogger(
            filename=csv_log_path,
            append=False
        )
    ]
    
    return callbacks
