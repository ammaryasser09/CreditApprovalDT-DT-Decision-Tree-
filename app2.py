import streamlit as st
import numpy as np
import onnxruntime as ort

@st.cache_resource
def load_model():
    return ort.InferenceSession('C:\\Users\\User\\decision_3\\decision_tree.onnx')

session = load_model()

st.title("Loan Approval Prediction API")
st.write("Enter exactly 13 values separated by commas (e.g., 35,1,2,4500,5,0,20000,1,5.5,30,10,720,0)")

input_str = st.text_input("Enter the values here")

if st.button("Predict"):
    try:
        input_list = list(map(float, input_str.strip().split(',')))
        if len(input_list) != 13:
            st.error(f"You must enter exactly 13 values, but you entered {len(input_list)}")
        else:
            input_list.extend([0.0, 0.0])  
            input_array = np.array([input_list], dtype=np.float32)
            input_name = session.get_inputs()[0].name
            ort_inputs = {input_name: input_array}
            prediction = session.run(None, ort_inputs)
            
            predicted_label = prediction[0][0]  
            st.success(f"Prediction: {predicted_label}")
    except Exception as e:
        st.error(f"An error occurred: {e}")
