
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.preprocessing import image
import numpy as np


model = MobileNetV2(weights="imagenet")

img_path = "sample.jpg"

img = image.load_img(img_path, target_size=(224,224))

x = image.img_to_array(img)

x = np.expand_dims(x, axis=0)

x = preprocess_input(x)


prediction = model.predict(x)

results = decode_predictions(prediction, top=5)[0]


print("Recognized Objects:")

for _, label, score in results:
    print(f"{label} : {score*100:.2f}%")
