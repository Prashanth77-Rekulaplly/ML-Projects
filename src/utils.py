import sys 
import pandas as pd
import numpy as np
import dill

import os

from src.exception import CustomException
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, 'wb') as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys)


## Now We Are Going to Perfrom model Evaluation and we will create a function called evaluate_models to evaluate the models and return the best model score and best model name.
def evaluate_models(X_train, y_train, X_test, y_test, models,params):
    try:
        report = {}

        for i in range(len(list(models))):
            model = list(models.values())[i]
            
            parameter =params[list(models.keys())[i]]

            #model.fit(X_train, y_train)  # Train the model
            
            gs=GridSearchCV(model,parameter,cv=3)  #Initialize the GridSearchCV with the model and parameters and cv=3 means 3 fold cross validation.
            gs.fit(X_train,y_train)    # Fit the model with the training data and find the best parameters.
            
            
            model.set_params(**gs.best_params_) # Set the best parameters to the model.
            model.fit(X_train,y_train)  # Fit the model with the training data and best parameters.
            
            
            

            y_train_pred = model.predict(X_train)  # Predict the model for train data

            y_test_pred = model.predict(X_test)  # Predict the model for test data

            train_model_score = r2_score(y_train, y_train_pred)  # Calculate the R2 score for train data

            test_model_score = r2_score(y_test, y_test_pred)  # Calculate the R2 score for test data

            report[list(models.keys())[i]] = test_model_score  # Store the test model score in the report dictionary

        return report

    except Exception as e:
        raise CustomException(e, sys)
    
    
def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)