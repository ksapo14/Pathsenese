import cv2
import supervision as sv
from inference import InferencePipeline
from inference.core.interfaces.stream.sinks import render_boxes

# Replace with your actual information
MODEL_ID = "crosswalk-aup9f-4ropd/1"
API_KEY = "xeKG2hj5zS2T8BPYbhSh"

# 1. Define what to do with the results (the "sink")
def on_prediction(predictions, video_frame):
    # This built-in sink displays the video with bounding boxes
    render_boxes(predictions=predictions, video_frame=video_frame)

# 2. Initialize the pipeline
# video_reference=0 points to your Arducam/USB webcam
pipeline = InferencePipeline.init(
    model_id=MODEL_ID,
    video_reference=0, 
    on_prediction=on_prediction,
    api_key=API_KEY,
    confidence=0.5
)

# 3. Start the local processing loop
pipeline.start()
pipeline.join()
