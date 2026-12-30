
## Logging means that the excution that probalbily happens we should able to log all those information,excurtion everything in some file so thar we can able track the if they errors and also even through the cutomer expection error  we will try to run 

## In Simple Words 


## Logging is like keeping a diary of what your program does. It records messages that you can check later—especially when something goes wrong.

##In an ML project, logs can help you see:

##when data loading or model training started 
## how training went, such as the model’s score
## what error occurred if something failed






import logging 
import os
from datetime import datetime

## for creating a log file name with current date and time so that we can easily track the logs based on the date and time
LOG_FILE_NAME = f"{datetime.now().strftime('%m%d%Y__%H%M%S')}.log"

## for creating a logs folder in the current working directory and if it already exists then it will not create it again
logs_path = os.path.join(os.getcwd(), "logs")

##It will create the logs folder if it does not exist and also it will create the log file with the current date and time in the logs folder
os.makedirs(logs_path,exist_ok=True)


LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE_NAME)

logging.basicConfig(
  filename=LOG_FILE_PATH,
  format="[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s",
  level=logging.INFO,
)



## It used to test the logging  file is working or not 
## For This we will use python .\src\logger.py
'''
if __name__ == "__main__":
  logging.info("Logging has started")
  
  '''
  
