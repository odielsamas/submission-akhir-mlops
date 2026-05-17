import tensorflow as tf
import tensorflow_transform as tft

from tensorflow.keras import layers
from tfx.components.trainer.fn_args_utils import FnArgs

from preprocessing import (
    transformed_name,
    LABEL_KEY,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)


# ==========================================
# Input Function
# ==========================================

def gzip_reader_fn(filenames):
    return tf.data.TFRecordDataset(
        filenames,
        compression_type='GZIP'
    )


def input_fn(
    file_pattern,
    tf_transform_output,
    num_epochs,
    batch_size=32
):

    transform_feature_spec = (
        tf_transform_output.transformed_feature_spec().copy()
    )

    dataset = tf.data.experimental.make_batched_features_dataset(
        file_pattern=file_pattern,
        batch_size=batch_size,
        features=transform_feature_spec,
        reader=gzip_reader_fn,
        num_epochs=num_epochs,
        label_key=transformed_name(LABEL_KEY)
    )

    return dataset


# ==========================================
# Build Model
# ==========================================

def build_model():

    inputs = {}

    encoded_features = []

    # ==========================================
    # Numerical Inputs
    # ==========================================
    for feature in NUMERICAL_FEATURES:

        input_layer = tf.keras.Input(
            shape=(1,),
            name=transformed_name(feature),
            dtype=tf.float32
        )

        inputs[transformed_name(feature)] = input_layer

        encoded_features.append(input_layer)

    # ==========================================
    # Categorical Inputs
    # ==========================================
    for feature in CATEGORICAL_FEATURES:

        input_layer = tf.keras.Input(
            shape=(1,),
            name=transformed_name(feature),
            dtype=tf.int64
        )

        inputs[transformed_name(feature)] = input_layer

        # CAST int64 -> float32
        cast_layer = tf.cast(input_layer, tf.float32)

        encoded_features.append(cast_layer)

    # ==========================================
    # Concatenate
    # ==========================================
    concatenated_inputs = layers.concatenate(
        encoded_features
    )

    # ==========================================
    # Dense Layers
    # ==========================================
    x = layers.Dense(64, activation='relu')(concatenated_inputs)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dense(16, activation='relu')(x)

    # ==========================================
    # Output Layer
    # ==========================================
    outputs = layers.Dense(
        3,
        activation='softmax'
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# ==========================================
# Serving Function
# ==========================================

def _get_serve_tf_examples_fn(
    model,
    tf_transform_output
):

    model.tft_layer = (
        tf_transform_output.transform_features_layer()
    )

    @tf.function
    def serve_tf_examples_fn(serialized_tf_examples):

        feature_spec = (
            tf_transform_output.raw_feature_spec()
        )

        feature_spec.pop(LABEL_KEY)

        parsed_features = tf.io.parse_example(
            serialized_tf_examples,
            feature_spec
        )

        transformed_features = model.tft_layer(
            parsed_features
        )

        return model(transformed_features)

    return serve_tf_examples_fn


# ==========================================
# Run Function
# ==========================================

def run_fn(fn_args: FnArgs):

    tf_transform_output = tft.TFTransformOutput(
        fn_args.transform_output
    )

    train_dataset = input_fn(
        fn_args.train_files,
        tf_transform_output,
        num_epochs=10
    )

    eval_dataset = input_fn(
        fn_args.eval_files,
        tf_transform_output,
        num_epochs=10
    )

    model = build_model()

    model.fit(
        train_dataset,
        validation_data=eval_dataset,
        epochs=10,
        steps_per_epoch=100,
        validation_steps=20
    )

    signatures = {
        'serving_default': (
            _get_serve_tf_examples_fn(
                model,
                tf_transform_output
            ).get_concrete_function(
                tf.TensorSpec(
                    shape=[None],
                    dtype=tf.string,
                    name='examples'
                )
            )
        )
    }

    model.save(
        fn_args.serving_model_dir,
        save_format='tf',
        signatures=signatures
    )