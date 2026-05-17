import os
import time
from typing import List, Dict

import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

# MODEL CONFIG

SERVING_MODEL_DIR = os.environ.get(
    "SERVING_MODEL_DIR",
    "serving_model/1778488819"
)

# PROMETHEUS METRICS

PRED_COUNTER = Counter(
    "predictions_total",
    "Total prediction requests"
)

PRED_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction latency seconds"
)

# FEATURE SCHEMA

# INTEGER FEATURES
INTEGER_FEATURES = [
    "Day",
    "Code_Complexity_Score",
    "Bugs_Introduced",
    "Stress_Level_1_10"
]

# FLOAT FEATURES
FLOAT_FEATURES = [
    "AI_Tool_Usage_%",
    "Hours_Coded",
    "Tasks_Completed",
    "Current_Burnout_Score"
]

# STRING FEATURES
CATEGORICAL_FEATURES = [
    "User_ID",
    "Experience_Level"
]

# LABELS

LABELS = [
    "Low",
    "Medium",
    "High"
]

# PYDANTIC SCHEMA

class Instance(BaseModel):

    user_id: str = Field(
        ...,
        alias="User_ID"
    )

    experience_level: str = Field(
        ...,
        alias="Experience_Level"
    )

    ai_tool_usage_percent: float = Field(
        ...,
        alias="AI_Tool_Usage_%"
    )

    day: int = Field(
        ...,
        alias="Day"
    )

    hours_coded: float = Field(
        ...,
        alias="Hours_Coded"
    )

    code_complexity_score: int = Field(
        ...,
        alias="Code_Complexity_Score"
    )

    bugs_introduced: int = Field(
        ...,
        alias="Bugs_Introduced"
    )

    tasks_completed: float = Field(
        ...,
        alias="Tasks_Completed"
    )

    stress_level_1_10: int = Field(
        ...,
        alias="Stress_Level_1_10"
    )

    current_burnout_score: float = Field(
        ...,
        alias="Current_Burnout_Score"
    )

    class Config:
        allow_population_by_field_name = True
        orm_mode = True


class BatchRequest(BaseModel):
    instances: List[Instance]

# FASTAPI APP

app = FastAPI(
    title="Burnout Risk Prediction API"
)

# LOAD MODEL

print(f"\nLoading model from: {SERVING_MODEL_DIR}")

model = tf.saved_model.load(SERVING_MODEL_DIR)

if (
    hasattr(model, "signatures")
    and "serving_default" in model.signatures
):
    serving_fn = model.signatures["serving_default"]
else:
    raise RuntimeError(
        "serving_default signature not found"
    )

print("\n========== INPUT SIGNATURE ==========")
print(serving_fn.structured_input_signature)

print("\n========== OUTPUT SIGNATURE ==========")
print(serving_fn.structured_outputs)

# TF FEATURE HELPERS

def _float_feature(value):

    return tf.train.Feature(
        float_list=tf.train.FloatList(
            value=[float(value)]
        )
    )


def _int64_feature(value):

    return tf.train.Feature(
        int64_list=tf.train.Int64List(
            value=[int(value)]
        )
    )


def _bytes_feature(value):

    if isinstance(value, str):
        value = value.encode("utf-8")

    return tf.train.Feature(
        bytes_list=tf.train.BytesList(
            value=[value]
        )
    )

# JSON -> TF EXAMPLE

def json_to_tfexample(instance_dict: Dict) -> bytes:

    features = {}

    # INTEGER FEATURES
    for feature_name in INTEGER_FEATURES:

        value = instance_dict.get(
            feature_name,
            0
        )

        features[feature_name] = _int64_feature(value)

    # FLOAT FEATURES
    for feature_name in FLOAT_FEATURES:

        value = instance_dict.get(
            feature_name,
            0.0
        )

        features[feature_name] = _float_feature(value)

    # STRING FEATURES
    for feature_name in CATEGORICAL_FEATURES:

        value = instance_dict.get(
            feature_name,
            ""
        )

        features[feature_name] = _bytes_feature(value)

    example = tf.train.Example(
        features=tf.train.Features(
            feature=features
        )
    )

    return example.SerializeToString()

# HOME

@app.get("/")
def home():

    return {
        "message": "Burnout Risk Prediction API"
    }

# HEALTH CHECK

@app.get("/health")
def health():

    return {
        "status": "ok"
    }

# METRICS

@app.get("/metrics")
def metrics():

    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

# PREDICT

@app.post("/predict")
def predict(req: BatchRequest):

    PRED_COUNTER.inc()

    start_time = time.time()

    try:

        print("\n========== REQUEST RECEIVED ==========")
        print(req)

        # convert json -> serialized tf example
        serialized_examples = [
            json_to_tfexample(
                instance.dict(by_alias=True)
            )
            for instance in req.instances
        ]

        print("\n========== TF EXAMPLE CREATED ==========")

        # convert to tensor
        tensor = tf.constant(
            serialized_examples,
            dtype=tf.string
        )

        print("\n========== RUNNING INFERENCE ==========")

        # run inference
        prediction = serving_fn(
            examples=tensor
        )

        print("\n========== INFERENCE FINISHED ==========")
        print(prediction)

        # get prediction probabilities
        predictions = list(
            prediction.values()
        )[0].numpy()[0]

        # get highest probability index
        predicted_index = int(
            tf.argmax(predictions)
        )

        # label
        predicted_label = LABELS[
            predicted_index
        ]

        # confidence
        confidence = float(
            predictions[predicted_index]
        )

        latency = time.time() - start_time

        PRED_LATENCY.observe(latency)

        return {

            "predicted_class": predicted_label,

            "confidence": confidence,

            "probabilities": {

                "Low": float(predictions[0]),

                "Medium": float(predictions[1]),

                "High": float(predictions[2])

            },

            "latency_seconds": latency
        }

    except Exception as e:

        import traceback

        print("\n========== ERROR ==========")
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )