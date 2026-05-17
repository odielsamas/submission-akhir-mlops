import tensorflow as tf
import tensorflow_transform as tft

LABEL_KEY = "Burnout_Risk"

NUMERICAL_FEATURES = [
    "Day",
    "AI_Tool_Usage_%",
    "Hours_Coded",
    "Code_Complexity_Score",
    "Bugs_Introduced",
    "Tasks_Completed",
    "Stress_Level_1_10",
    "Current_Burnout_Score",
]

CATEGORICAL_FEATURES = [
    "Experience_Level",
]


def transformed_name(key):
    return key + "_xf"


def preprocessing_fn(inputs):
    outputs = {}

    # ======================================
    # Numerical Features
    # ======================================
    for feature in NUMERICAL_FEATURES:
        outputs[transformed_name(feature)] = tft.scale_to_z_score(
            inputs[feature]
        )

    # ======================================
    # Categorical Features
    # ======================================
    for feature in CATEGORICAL_FEATURES:
        outputs[transformed_name(feature)] = tft.compute_and_apply_vocabulary(
            inputs[feature]
        )

    # ======================================
    # Label Encoding
    # Low -> 0
    # Medium -> 1
    # High -> 2
    # ======================================

    label = inputs[LABEL_KEY]

    label = tf.strings.lower(label)

    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant([
                "low",
                "medium",
                "high"
            ]),
            values=tf.constant([
                0,
                1,
                2
            ], dtype=tf.int64)
        ),
        default_value=-1
    )

    outputs[transformed_name(LABEL_KEY)] = table.lookup(label)

    return outputs