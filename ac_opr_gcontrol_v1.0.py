# -*- coding: utf-8 -*-
import subprocess
import os
from glob import glob
from datetime import datetime
import dlp
import pandas as pd
import argparse
import sys

##### parameter 불러오기 ####################
def params_init():
    
    global params 
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--destination', type=int, default=100, metavar='N')
        
    if 'ipykernel' in sys.modules:
        args = parser.parse_args([])
    else:
        args = parser.parse_args()
        
    params = vars(args)
 
    
    # LOAD PARAMETERS FROM JOB_PARAMETERS & PIPELINE_PARAMETERS
    for eachkey in params:
        if eachkey in dlp.job_parameters.keys():
            try:
                eachparam= int(dlp.job_parameters[eachkey])
            except:
                try:
                    eachparam= float(dlp.job_parameters[eachkey])
                except:
                    eachparam = dlp.job_parameters[eachkey]
                    
            params[eachkey]=eachparam
 
        elif eachkey in dlp.pipeline_parameters.keys():
            try:
                eachparam= int(dlp.pipeline_parameters[eachkey])
            except:
                try: 
                    eachparam= float(dlp.pipeline_parameters[eachkey])
                except:
                    eachparam = dlp.pipeline_parameters[eachkey]
            params[eachkey]=eachparam
 
        print('** PARAMS // %s: %s, dtype:%s'%(eachkey,params[eachkey],type(params[eachkey])))


params_init()
destination = params['destination']
dlp.logger.info(f'destination은 {destination}입니다.')


def install(name):
    subprocess.call(['pip', 'install', name])

install('pygam')    
    

## 1: 운영, 0: 개발
if destination == 1:
    dlp.logger.info('운영 배치입니다.')
    aml_path = dlp.dataset_paths['AML']

elif destination == 0:
    dlp.logger.info('개발 배치입니다.')
    aml_path = dlp.dataset_paths['AML_D']
else:
    dlp.logger.info('destination 설정 오류입니다.')

path = os.getcwd()
ac_opr_ga = sorted(glob('./src/ga/operate_ga.py'))[-1]
ac_opr_ga_dashboard = sorted(glob('./src/ga/operate_ga_dashboard*.py'))[-1]

date = datetime.today().strftime("%Y-%m-%d")

## GA 시그널 산출
subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_ga), date, aml_path])

## 대시보드용 테이블 적재
subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_ga_dashboard), date, str(destination)])

