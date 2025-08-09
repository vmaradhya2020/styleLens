import streamlit as st
import os
from PIL import Image
import pickle
import numpy as np
from numpy.linalg import norm
from tensorflow.keras.preprocessing import image
import tensorflow as tf
from tensorflow.keras.layers import GlobalMaxPooling2D, Dense, Dropout
from tensorflow.keras.applications.resnet import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors

# Build and compile the model
@st.cache_resource
def build_model():
    resnet_model = ResNet50(weights=None, include_top=False, input_shape=(224, 224, 3))
    # resnet_model.load_weights('C:/Users/aradhyamathv/fashioncode_docker/weights/resnet/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5')
    resnet_model.load_weights('/app/weights/resnet/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5')

    resnet_model.trainable = False  # Keep ResNet50 frozen

    # Adding layers for classification (Fine-tuning)
    model = tf.keras.Sequential([
        resnet_model,
        GlobalMaxPooling2D()
    ])
    return model

# Load the model
model = build_model()

# Load precomputed features and file names
@st.cache_resource
def load_data():
    # file_names_path = 'C:/Users/aradhyamathv/fashioncode_docker/results_pkl/filenames_train_resnet50.pkl'
    # features_list_path = 'C:/Users/aradhyamathv/fashioncode_docker/results_pkl/embeddings_train_resnet50.pkl'  

    file_names_path = '/app/results_pkl/filenames_train_resnet50.pkl'
    features_list_path = '/app/results_pkl/embeddings_train_resnet50.pkl'  

    if not os.path.exists(file_names_path):
        st.error(f"File not found: {file_names_path}")
        return None, None

    if not os.path.exists(features_list_path):
        st.error(f"File not found: {features_list_path}")
        return None, None

    file_names = pickle.load(open(file_names_path, 'rb'))
    features_list = np.array(pickle.load(open(features_list_path, 'rb')))
    return file_names, features_list

file_names, features_list = load_data()

if file_names is None or features_list is None:
    st.stop()

# Update file paths
old_path_segment = '/kaggle/input/dataset-fashion/img/'
# old_path_segment = 'C:/Fashion_code/DATASET_VS1/img/'
new_path_segment = '/app/DATASET_VS1/img/'

updated_file_names = [file_name.replace('\\', '/').replace(old_path_segment, new_path_segment) for file_name in file_names]
# updated_file_names = [Image_Path.replace(old_path_segment, new_path_segment).replace('\\', '/') for Image_Path in file_names]
# print(updated_file_names)

# Feature extraction function
def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))  # Resent requires 224X224 input size
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img).flatten()
    normalized_result = result / norm(result)
    return normalized_result

# Recommendation function
def recommend(features, features_list, neighbors):
    # knn = NearestNeighbors(n_neighbors=neighbors, algorithm='ball_tree', metric='cosine')  -- not working
    # knn = NearestNeighbors(n_neighbors=neighbors, algorithm='kd_tree', metric='euclidean') - working
    # knn = NearestNeighbors(n_neighbors=neighbors, algorithm='ball_tree', metric='euclidean') - working
    # knn = NearestNeighbors(n_neighbors=neighbors, algorithm='brute', metric='euclidean')  -- working
    knn = NearestNeighbors(n_neighbors=neighbors, algorithm='brute', metric='cosine')
    
    knn.fit(features_list)
    distances, indices = knn.kneighbors([features])
    return indices

st.title('STYLE LENS Capstone Project - Fashion Recommender System.....')

# Function to save uploaded file
def save_uploaded_file(uploaded_file):
    try:
        # Set the directory for uploads in Kaggle
        # uploads_dir = 'C:/Users/aradhyamathv/fashioncode_docker/output/uploads'
        uploads_dir = '/app/output/uploads'

        # Create the directory if it doesn't exist
        os.makedirs(uploads_dir, exist_ok=True)

        # Save the uploaded file
        with open(os.path.join(uploads_dir, uploaded_file.name), 'wb') as f:
            f.write(uploaded_file.getbuffer())

        # Return the full path of the saved file
        return os.path.join(uploads_dir, uploaded_file.name)

    except Exception as e:
        st.error(f"Error: {e}")
        return None

# Initialize session state for search history and recommendations
if 'search_history' not in st.session_state:
    st.session_state.search_history = []

if 'current_recommendations' not in st.session_state:
    st.session_state.current_recommendations = []

uploaded_file = st.file_uploader("Upload any image and check the recommendation..")

neighbors = st.slider("Please choose the desired number of recommendations that resemble the input image..", 1, 10, 5)


if uploaded_file is not None:
    img_path = save_uploaded_file(uploaded_file)
    if img_path:
        disp_image = Image.open(uploaded_file)
        st.image(disp_image, caption="Uploaded Image from repository ", width=300)

        features = extract_features(img_path, model)
        indices = recommend(features, features_list, neighbors)

        st.write(f'{neighbors} suggestions that resemble your input image')        

        cols = st.columns(neighbors)

        for i in range(min(neighbors, len(indices[0]))):
            try:
                with cols[i]:
                    st.image(updated_file_names[indices[0][i]], width=200)
            except Exception as e:
                st.error(f"Could not load image {updated_file_names[indices[0][i]]}. Error: {e}")

        # Store the current recommendations (top 2)
        current_recommendations = [updated_file_names[indices[0][0]], updated_file_names[indices[0][1]]]

        # Update session state for search history (maintain only the last 6)
        st.session_state.search_history = current_recommendations + st.session_state.search_history
        st.session_state.search_history = st.session_state.search_history[:6]

# Display the search history (recently viewed images)
if st.session_state.search_history:
    # st.header("Recently viewed image ")
    st.write(f'Recently viewed images')
    cols = st.columns(6)
    for i, col in enumerate(cols):
        if i < len(st.session_state.search_history):
            try:
                col.image(st.session_state.search_history[i], width=200)
            except Exception as e:
                st.error(f"Could not load image {st.session_state.search_history[i]}. Error: {e}")
