## Data ingestion means bringing data from a source into your ML project so that you can process and train a machine learning model.
## It means reading data from a source and converting it into a format that can be used for analysis and modeling.

## Important  Defination:"Data ingestion is the process of collecting and importing data from different sources into an ML pipeline so that it can be further processed, transformed, and used for model training."


import  os
import sys
from src.logger import logging
from src.exception import CustomException
import pandas as pd
import numpy as np

## Now Import the Train Test Split from sklearn.model_selection
from sklearn.model_selection import train_test_split

##Now import the dataclass from dataclasses module to create a class for data ingestion configuration for class variables
from dataclasses import dataclass


## Now import the DataTransformation class and DataTransformationConfig class from data_transformation.py file to use the preprocessor object and save it into the artifacts folder as preprocessor.pkl file.

from src.components.data_transformation import DataTransformation
from src.components.data_transformation import DataTransformationConfig 

## Now import the ModelTrainer class and ModelTrainerConfig class from model_trainer.py file to use the trained model object and save it into the artifacts folder as model.pkl file.
from src.components.model_trainer import ModelTrainerConfig
from src.components.model_trainer import ModelTrainer

## Class variables store configuration values, such as file paths. The actual train-test splitting happens inside the data ingestion component's method. It measn Firstly we need the input data  and for output we wil use artifacts folder to store 

@dataclass
class DataIngestionConfig:
  train_data_path:str=os.path.join('artifacts','train.csv')
  test_data_path:str=os.path.join('artifacts','test.csv')
  raw_data_path:str=os.path.join('artifacts','data.csv')
  
  
  ## Now We Will Create the DataIngestion class to store the DataIngestionConfig class variables  when we will call the DataIngestion class it will automatically create the DataIngestionConfig class variables and we can use those variables in the DataIngestion class methods.

class DataIngestion:
  def __init__(self):
    self.ingestion_config=DataIngestionConfig()
    
  ## Now We will create the initiate_data_ingestion method to read the data from the source and split it into train and test data and save it into the artifacts folder.    
  def initiate_data_ingestion(self):
    logging.info('Entered the data injestion method or component')
    try:
      df = pd.read_csv('notebook/Data/stud.csv')
      logging.info('Read the dataset as dataframe')
      
      
      ## now we will create the make_directories method to create the artifacts folder if it does not exist and also we will create the train and test data files in the artifacts folder.
      os.makedirs(os.path.dirname(self.ingestion_config.train_data_path),exist_ok=True)
      
      ## Now we will save the raw data into the artifacts folder as data.csv file.
      df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)
      logging.info('Train test split initiated')
      
      ## Now we will split the data into train and test data using the train_test_split method from sklearn.model_selection and save it into the artifacts folder as train.csv and test.csv files.
      train_set,test_set=train_test_split(df,test_size=0.20,random_state=42)
      train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
      test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)
      logging.info('Train test split completed')
      
      
      return(
        self.ingestion_config.train_data_path,
        self.ingestion_config.test_data_path
      )
      
    except Exception as e:
      raise CustomException(e,sys)
  
  
## To Run this we will use 
##if __name__=="__main__":
 ## obj=DataIngestion()
  ##obj.initiate_data_ingestion()
  
  
  
  ## You Can Run the 
## python src/components/data_ingestion.py 

##".\.venv\Scripts\python.exe" -m src.components.data_ingestion

##".\.venv\Scripts\python.exe" src/components/data_ingestion.py      ## They will create the artifacts folder and save the train.csv and test.csv files in it. are been saved

## And it Gitignore file we will add in the enviroment add artifacts/ ok    





## To Run to combine the DataTransformation and DataIngestion we will use the below code in the main.py file.
#if __name__=="__main__":
 # obj=DataIngestion()
  #train_data,test_data=obj.initiate_data_ingestion()
  
  ## Call the Dattransformation and initiate_data_transformation method to get the preprocessor object and save it into the artifacts folder as preprocessor.pkl file.
  ## data_transformation=DataTransformation()
  ## data_transformation.initiate_data_transformation(train_data,test_data)
  
  ## python src/components/data_ingestion.py  In the Airfaacts folder u  will get preprocessor.pkl file ok
  
  
  ## To Run the ModelTrainer  
  
if __name__=="__main__":
  obj=DataIngestion()
  train_data,test_data=obj.initiate_data_ingestion()
  
  data_transformation=DataTransformation()
  train_arr,test_arr,_=data_transformation.initiate_data_transformation(train_data,test_data)
  
  model_trainer=ModelTrainer()
  print(model_trainer.initiate_model_trainer(train_arr,test_arr))


  ## python src/components/data_ingestion.py  
## 0.8804332983749565 r2 sscore i got   and observe that the  model.pkl file in the artifacts folder. was created  It is the best model which we will use for prediction in the future.
