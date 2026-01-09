# -*- coding: utf-8 -*-
import subprocess
import multiprocessing
import os
from glob import glob
from datetime import datetime
import dlp

path = os.getcwd()



opr_update = sorted(glob('1-2_opr_data_update*.py'))[-1]
opr_prep = sorted(glob('2_opr_preprocess*.py'))[-1]
opr_basemodel = sorted(glob('3_opr_predict_base_model*.py'))[-1]
opr_ensemble = sorted(glob('4_opr_ensemble*.py'))[-1]
opr_brent = sorted(glob('5_opr_brent*.py'))[-1]
opr_dashboard = sorted(glob('6_opr_dashboard*.py'))[-1]

date = datetime.now().strftime('%Y-%m-%d')


import time
start = time.time()
try:
    
    subprocess.check_output(['python3', '{}/{}'.format(path, opr_update), date])
    update_end_time = time.time()
    dlp.logger.info('update 소요시간 :{}'.format(update_end_time - start))
    
    subprocess.check_output(['python3', '{}/{}'.format(path, opr_prep), date])
    prep_end_time = time.time()
    dlp.logger.info('preprocess 소요시간 :{}'.format(prep_end_time - update_end_time))
    
    subprocess.check_output(['python3', '{}/{}'.format(path, opr_basemodel), date])
    basemodel_end_time = time.time()
    dlp.logger.info('basemodel 소요시간 :{}'.format(basemodel_end_time - prep_end_time))
    
    subprocess.check_output(['python3', '{}/{}'.format(path, opr_ensemble), date])
    ens_end_time = time.time()
    dlp.logger.info('ENS 소요시간 :{}'.format(ens_end_time - basemodel_end_time))
    
    subprocess.check_output(['python3', '{}/{}'.format(path, opr_brent), date])
    brent_end_time = time.time()
    dlp.logger.info('brent 소요시간 :{}'.format(brent_end_time - ens_end_time))
    
    subprocess.check_output(['python3', '{}/{}'.format(path, opr_dashboard), date])
    dashboard_end_time = time.time()
    dlp.logger.info('RANK 소요시간 :{}'.format(dashboard_end_time - brent_end_time))
    
    

except subprocess.CalledProcessError as e:
    raise RuntimeError("command '{}' \n return with error (code {}): \n{}".format(e.cmd, e.returncode, e.output))