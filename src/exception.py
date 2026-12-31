import sys
##import logging
from src.logger import logging

### for creating a function which will return the error message with file name and line number
def error_message_detail(error,error_detail:sys):
  __,_,exc_tb = error_detail.exc_info()
  file_name=exc_tb.tb_frame.f_code.co_filename
  error_message = "Error occured in python script name [{0}] line number [{1}] error message [{2}]".format(file_name, exc_tb.tb_lineno, str(error))
  
  return error_message



## for creating a custom exception class which will inherit from the base exception class
class CustomException(Exception):
  def __init__(self,error_message,error_detail:sys):
    super().__init__(error_message)
    self.error_message = error_message_detail(error_message,error_detail=error_detail)

## for printing the error message when we call the object of this class
  def __str__(self):
    return self.error_message
  
  

## IT is usef for checking the custom exception class is working or not

if __name__ == "__main__":
  
  try:
    a = 1/0
  except Exception as e:
    logging.info("Divide by zero error")
    raise CustomException(e,sys)  
    
  
  
  
  