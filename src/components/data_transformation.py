## Apply feature engineering, data cleaning, encoding, scaling, and normalization.

import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object    ## See code in src/utils.py file to understand the save_object method. It is used to save the preprocessor object into the artifacts folder as preprocessor.pkl file.


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        try:
            numerical_columns = ["writing_score", "reading_score"]
            categorical_columns = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course",
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            )
            
            logging.info(f"Numerical Columns: {numerical_columns}")
            
            logging.info(f"Categorical Columns: {categorical_columns}")
                      
             ##  Now we have Combine the numerical and categorical Column as one pipeline 

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns),
                ]
            )
            
            return preprocessor
        except Exception as e:
            raise CustomException(e, sys)
          
          ## Now we will create the initiate_data_transformation method to apply feature engineering, data cleaning, encoding, scaling, and normalization on the train and test data and save the preprocessor object into the artifacts folder as preprocessor.pkl file.

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            
            logging.info("Read train and test data completed")
            logging .info("Obtaining preprocessing object")
            
            
            target_column_name = "math_score"

            input_train_df = train_df.drop(columns=[target_column_name])
            target_train_df = train_df[target_column_name]

            input_test_df = test_df.drop(columns=[target_column_name])
            target_test_df = test_df[target_column_name]
            
            logging.info(f"Applying preprocessing object on training and testing datasets.")
            
            preprocessing_obj = self.get_data_transformer_object()
            
            

            input_train_arr = preprocessing_obj.fit_transform(input_train_df)
            input_test_arr = preprocessing_obj.transform(input_test_df)
            
            ##np.c means that we are concatenating the input_train_arr and target_train_df along the second axis (columns) to create a new array train_arr. Similarly, we are concatenating input_test_arr and target_test_df to create test_arr. This is done to combine the features and target variable into a single array for training and testing purposes.
             
            ## In Simple Words np.c_ joins the features and target column side-by-side into one array. We do this for both training (train_arr) and testing (test_arr) data so they are easier to handle together.
            
            

            train_arr = np.c_[input_train_arr, np.array(target_train_df)]
            test_arr = np.c_[input_test_arr, np.array(target_test_df)]
            
            ## Now we will create the make_directories method to create the artifacts folder if it does not exist and also we will save the preprocessor object into the artifacts folder as preprocessor.pkl file.

            os.makedirs(
                os.path.dirname(self.data_transformation_config.preprocessor_obj_file_path),
                exist_ok=True,
            )
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj,
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            raise CustomException(e, sys)

        
        
        
        
        
        
      


