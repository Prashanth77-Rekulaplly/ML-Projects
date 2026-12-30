
from setuptools import setup, find_packages

def get_requriments(file_path:str)->list[str]:
  
  HYPEN_E_DOT='-e .'

  with open(file_path) as file_obj:
    requriments=[req.strip() for req in file_obj]
    
    if HYPEN_E_DOT in requriments:
      requriments.remove(HYPEN_E_DOT)

    return requriments
    
setup(
    name="Ml Project",
    version="0.0.1",
    author="Prashanth",
    author_email="prashanthp331@gmail.com",
    packages=find_packages(),
    install_requires=get_requriments('requirements.txt')
)
