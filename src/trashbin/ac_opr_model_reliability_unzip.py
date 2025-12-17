import zipfile
import os
def unzip_file(zip_file,extract_to):
    with zipfile.ZipFile(zip_file,'r') as zip_ref:
        zip_ref.extractall(extract_to)       
        
zip_file='ac_opr_model_reliability_packages.zip'
extract_to=os.path.join(os.getcwd(),'mr_packages')
if not os.path.exists(extract_to):
    os.makedirs(extract_to)
unzip_file(zip_file,extract_to)