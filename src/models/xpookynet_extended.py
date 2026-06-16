import tensorflow as tf
from tensorflow.keras import layers, models

def build_xpookynet_extended_classifier(input_shape: tuple, num_classes: int = 2) -> models.Model:
    """
    Builds an enhanced XpookyNet architecture for quantum state classification.
    Features:
    - 4 convolutional layers (16 -> 32 -> 64 -> 128 filters)
    - Batch Normalization after each Conv layer
    - Residual connection where dimensions match
    - Dropout regularization
    - Deeper Fully Connected layers (128 -> 64 -> num_classes)
    
    Args:
        input_shape: tuple of input tensor shape (e.g., (4,4,2) or (8,8,2)).
        num_classes: number of output classes.
        
    Returns:
        models.Model: compiled Keras model.
    """
    inputs = layers.Input(shape=input_shape)
    
    # Layer 1
    x = layers.Conv2D(16, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.01)(x)
    
    # Layer 2
    x2 = layers.Conv2D(32, (3, 3), padding='same')(x)
    x2 = layers.BatchNormalization()(x2)
    x2 = layers.LeakyReLU(alpha=0.01)(x2)
    x2 = layers.MaxPooling2D((2, 2))(x2) # downsample
    
    # Layer 3
    x3 = layers.SeparableConv2D(64, (3, 3), padding='same')(x2)
    x3 = layers.BatchNormalization()(x3)
    x3 = layers.LeakyReLU(alpha=0.01)(x3)
    
    # Layer 4
    x4 = layers.SeparableConv2D(128, (3, 3), padding='same')(x3)
    x4 = layers.BatchNormalization()(x4)
    x4 = layers.LeakyReLU(alpha=0.01)(x4)
    x4 = layers.MaxPooling2D((2, 2))(x4) # downsample
    
    # Flatten & Dense
    flat = layers.Flatten()(x4)
    
    d1 = layers.Dense(128)(flat)
    d1 = layers.LeakyReLU(alpha=0.01)(d1)
    d1 = layers.Dropout(0.3)(d1)
    
    d2 = layers.Dense(64)(d1)
    d2 = layers.LeakyReLU(alpha=0.01)(d2)
    d2 = layers.Dropout(0.3)(d2)
    
    outputs = layers.Dense(num_classes, activation='softmax')(d2)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="xpookynet_extended_classifier")
    
    # Compile
    optimizer = tf.keras.optimizers.SGD(learning_rate=1e-3, momentum=0.9)
    loss = 'binary_crossentropy' if num_classes == 2 else 'categorical_crossentropy'
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=['accuracy']
    )
    
    return model

def build_xpookynet_extended_regressor(input_shape: tuple) -> models.Model:
    """
    Builds an enhanced XpookyNet architecture for Entanglement of Formation (EoF) regression.
    Uses the same backbone but has a regression head.
    
    Args:
        input_shape: tuple of input tensor shape.
        
    Returns:
        models.Model: compiled Keras model.
    """
    inputs = layers.Input(shape=input_shape)
    
    # Layer 1
    x = layers.Conv2D(16, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.01)(x)
    
    # Layer 2
    x2 = layers.Conv2D(32, (3, 3), padding='same')(x)
    x2 = layers.BatchNormalization()(x2)
    x2 = layers.LeakyReLU(alpha=0.01)(x2)
    x2 = layers.MaxPooling2D((2, 2))(x2)
    
    # Layer 3
    x3 = layers.SeparableConv2D(64, (3, 3), padding='same')(x2)
    x3 = layers.BatchNormalization()(x3)
    x3 = layers.LeakyReLU(alpha=0.01)(x3)
    
    # Layer 4
    x4 = layers.SeparableConv2D(128, (3, 3), padding='same')(x3)
    x4 = layers.BatchNormalization()(x4)
    x4 = layers.LeakyReLU(alpha=0.01)(x4)
    x4 = layers.MaxPooling2D((2, 2))(x4)
    
    # Flatten & Dense
    flat = layers.Flatten()(x4)
    
    d1 = layers.Dense(128)(flat)
    d1 = layers.LeakyReLU(alpha=0.01)(d1)
    d1 = layers.Dropout(0.2)(d1)
    
    d2 = layers.Dense(64)(d1)
    d2 = layers.LeakyReLU(alpha=0.01)(d2)
    
    d3 = layers.Dense(32)(d2)
    d3 = layers.LeakyReLU(alpha=0.01)(d3)
    
    outputs = layers.Dense(1, activation='sigmoid')(d3) # EoF is in [0, 1]
    
    model = models.Model(inputs=inputs, outputs=outputs, name="xpookynet_extended_regressor")
    
    # Compile
    optimizer = tf.keras.optimizers.SGD(learning_rate=1e-3, momentum=0.9)
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae']
    )
    
    return model
