import pandas as pd
melbourne_file_path = 'melb_data.csv' #save file path
melbourne_data = pd.read_csv(melbourne_file_path) #read the data, returns a "DataFrame object"(table with rows and columns)
#.describe() returns an overview of the entire csv(if no column is specified) with columns and rows
#.columns returns all the columns
#.dropna(axis=0) drops the rows whose columns have null items, axis=0 means rows, axis=1 means columns, think of na as not available
melbourne_data = melbourne_data.dropna(axis=0)
y = melbourne_data.Price #the prediction target, called y by convention. This is the column we want to predict.
melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude'] #column names
X = melbourne_data[melbourne_features] #features, called  x by convention. These are columns that are inputted to the model, later used to make predictions
#this selects melbourne_features as the columns to display, I could also display only 'Rooms' or manually by:
#melbourne_data[['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']] or melbourne_data['Rooms']
X.describe() #overview of the values in the columns that were just selected
X.head() #the first 5 rows(0 - 4)

#steps in building a model:
# Define: What type of model will it be? A decision tree? Some other type of model? Some other parameters of the model type are specified too.
# Fit: Capture patterns from provided data. This is the heart of modeling.
# Predict: Just what it sounds like
# Evaluate: Determine how accurate the model's predictions are.
from sklearn.tree import DecisionTreeRegressor

#Define Model as DecisionTreeRegressor(regressor meaning decision tree but for numbers, classifier is for tags/classes)
melbourne_model = DecisionTreeRegressor(random_state=1) #Random state sets the random seed so the model produces the same result everytime. It could be 1, 2, any number.
#Fit the X and y values, the features and the prediction target
melbourne_model.fit(X, y)
#Now that it has captured patterns, predict the price(prediction target) for the first 5 houses
melbourne_model.predict(X.head())
