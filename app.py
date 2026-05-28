import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

\
st.set_page_config(
    page_title="Heritage Damage Intelligence",
    layout="centered"
)

st.title("🏛️ Heritage Damage Intelligence")
st.write("Upload a masonry image for automated damage analysis.")


@st.cache_resource
def load_models():
    binary_model = tf.keras.models.load_model("damage_binary_model.keras")
    multiclass_model = tf.keras.models.load_model("stage2_model.keras")

    return binary_model, multiclass_model


binary_model, multiclass_model = load_models()


damage_classes = [
    "Crack",
    "Surface",
    "Vegetation"
]


IMG_SIZE = 160


def preprocess_image(image):

    image = image.resize((IMG_SIZE, IMG_SIZE))

    image = np.array(image).astype(np.float32)

    if image.shape[-1] == 4:
        image = image[:, :, :3]

    image = np.expand_dims(image, axis=0)

    return image


def estimate_severity(confidence):

    if confidence < 0.60:
        return "Minor"

    elif confidence < 0.85:
        return "Moderate"

    else:
        return "Severe"


uploaded_file = st.file_uploader(
    "Upload Masonry Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    processed_image = preprocess_image(image)


    binary_pred = binary_model.predict(processed_image, verbose=0)[0][0]

    st.subheader("Stage 1 : Damage Detection")

    if binary_pred < 0.5:

        confidence = (1 - binary_pred) * 100

        st.success("✅ No Structural Damage Detected")

        st.write(f"Confidence : {confidence:.2f}%")

    else:

        confidence = binary_pred * 100

        st.error("⚠️ Structural Damage Detected")

        st.write(f"Damage Confidence : {confidence:.2f}%")


        st.subheader("Stage 2 : Damage Classification")

        multi_pred = multiclass_model.predict(
            processed_image,
            verbose=0
        )

        class_index = np.argmax(multi_pred)

        predicted_class = damage_classes[class_index]

        class_confidence = float(np.max(multi_pred))

        severity = estimate_severity(class_confidence)

        
        st.success(f"Predicted Damage Type : {predicted_class}")

        st.write(
            f"Classification Confidence : "
            f"{class_confidence * 100:.2f}%"
        )

        st.write(f"Severity Level : {severity}")


        st.subheader("Prediction Probabilities")

        probabilities = {
            damage_classes[i]: float(multi_pred[0][i])
            for i in range(len(damage_classes))
        }

        st.bar_chart(probabilities)