## In the model Trainer we willl  Try to  perfrom with all  algorthims and find the best model 

import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import (AdaBoostRegressor,
                              GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging


from src.utils import save_object,evaluate_models


## Firstly we Need the input Data  that must be requried for the model Training 

@dataclass
class ModelTrainerConfig:
    trained_model_file_path=os.path.join('artifacts','model.pkl')
    
    
class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=ModelTrainerConfig()

    ## Now Give me Output the Data Transformation and ModelTrainerConfig class variables to save the model.pkl file in the artifacts folder.
    def initiate_model_trainer(self,train_array,test_array):
        try:
            logging.info('Split the Train and Test input Data')
            X_train,y_train,X_test,y_test=(
                train_array[:,:-1],  #It measn all the rows and all the columns except the last column
                train_array[:,-1],   #It measn all the rows and only the last column
                test_array[:,:-1],
                test_array[:,-1]
            )
            
            models={
                "Random Forest":RandomForestRegressor(),
                "Decision Tree":DecisionTreeRegressor(),
                "Gradient Boosting":GradientBoostingRegressor(),
                "K-Neighbors Regressor":KNeighborsRegressor(),
                "Linear Regression":LinearRegression(),
                "XGBRegressor":XGBRegressor(),
                "CatBoost Regressor":CatBoostRegressor(verbose=False),
                "AdaBoost Regressor":AdaBoostRegressor()
            }
            
            ## Now We Are Perfroming Hyperparameter Tuning for all the models
            
            params={
                "Decision Tree": {
                    'criterion':['squared_error', 'absolute_error', 'poisson'],
                    # 'splitter':['best','random'],
                    # 'max_features':['sqrt','log2'],
                },
                "Random Forest":{
                    # 'criterion':['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
                 
                    # 'max_features':['sqrt','log2',None],
                    'n_estimators': [8,16,32,64,128,256]
                },
                "Gradient Boosting":{
                    # 'loss':['squared_error', 'huber', 'absolute_error', 'quantile'],
                    'learning_rate':[.1,.01,.05,.001],
                    'subsample':[0.6,0.7,0.75,0.8,0.85,0.9],
                    # 'criterion':['squared_error', 'friedman_mse'],
                    # 'max_features':['auto','sqrt','log2'],
                    'n_estimators': [8,16,32,64,128,256]
                },
                "K-Neighbors Regressor":{},
                "Linear Regression":{},
                "XGBRegressor":{
                    'learning_rate':[.1,.01,.05,.001],
                    'n_estimators': [8,16,32,64,128,256]
                },
                "CatBoost Regressor":{
                    'depth': [6,8,10],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'iterations': [30, 50, 100]
                },
                "AdaBoost Regressor":{
                    'learning_rate':[.1,.01,0.5,.001],
                    # 'loss':['linear','square','exponential'],
                    'n_estimators': [8,16,32,64,128,256]
                }
                
            }
            
            model_report:dict=evaluate_models(X_train=X_train,y_train=y_train,X_test=X_test,y_test=y_test,models=models,params=params)
            
            #to get the best model score from the dictionary we will use the max function and get the key with the maximum value.
            best_model_score=max(sorted(model_report.values()))
            
            ## To get the best model name from the dictionary we will use the max function and get the key with the maximum value.
            best_model_name=list(model_report.keys())[list(model_report.values()).index(best_model_score)]
            
            best_model=models[best_model_name]
            
            ## Now we are assign the threshold value for the best model score to check if the best model score is less than 0.6 then we will raise an exception.
            if best_model_score<0.6:
                raise Exception('No best Model Found')
              
            logging.info(f"Best Model Found on both Training and testing Dataset: {best_model_name} (R2: {best_model_score:.4f})")
            
            ## Save the best model into the artifacts folder as model.pkl file using the save_object method from the utils.py file.
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )
            
            predicted=best_model.predict(X_test)
            
            r2_square=r2_score(y_test,predicted)
            return r2_square
            
        except Exception as e:
            raise CustomException(e,sys)
                  
   
