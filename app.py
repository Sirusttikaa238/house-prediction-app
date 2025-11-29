import streamlit as st
import pandas as pd
import joblib
# import numpy as np # Not strictly necessary for this fix, but generally good for ML apps

# Load the trained model (which is a Pipeline)
model = joblib.load('house_model.pkl')

st.title('House Price Prediction App')
st.write('Enter the details of the house to get a price prediction.')

# Input fields for features
longitude = st.number_input('Longitude', value=-122.0, format="%.4f")
latitude = st.number_input('Latitude', value=37.5, format="%.4f")
housing_median_age = st.number_input('Housing Median Age', value=30, min_value=1, max_value=100)
total_rooms = st.number_input('Total Rooms', value=2000, min_value=1)
total_bedrooms = st.number_input('Total Bedrooms', value=400, min_value=1)
population = st.number_input('Population', value=1000, min_value=1)
households = st.number_input('Households', value=350, min_value=1)
median_income = st.number_input('Median Income (in tens of thousands)', value=5.0, format="%.2f")
ocean_proximity = st.selectbox('Ocean Proximity', ['<1H OCEAN', 'INLAND', 'NEAR OCEAN', 'NEAR BAY', 'ISLAND'])

# Predict button
if st.button('Predict Price'):
    # Create a DataFrame from user inputs
    input_data = pd.DataFrame([[
        longitude, latitude, housing_median_age, total_rooms, total_bedrooms,
        population, households, median_income, ocean_proximity
    ]],
    columns=[
        'longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms',
        'population', 'households', 'median_income', 'ocean_proximity'
    ])

    # Explicitly ensure the categorical column is treated as a string/object type
    # This is consistent with how pandas loads CSVs and how OneHotEncoder expects it.
    input_data['ocean_proximity'] = input_data['ocean_proximity'].astype(str)

    # Extract the preprocessor and regressor steps from the loaded Pipeline
    preprocessor_step = model.named_steps['preprocessor']
    regressor_step = model.named_steps['regressor']

    # Transform the input data using the preprocessor
    # This will handle the one-hot encoding for 'ocean_proximity'
    transformed_input = preprocessor_step.transform(input_data)

    # Make prediction using the regressor on the transformed data
    predicted_price = regressor_step.predict(transformed_input)[0]

    st.success(f'Predicted House Price: ${predicted_price * 100000:.2f}')
