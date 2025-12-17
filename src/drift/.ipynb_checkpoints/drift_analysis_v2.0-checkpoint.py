# -*- coding: utf-8 -*-
import subprocess
import sys
sys.path.insert(0,'./src/common')
sys.path.insert(0,'./src/drift/drift_packages')

import DBHelper_AC as dbh 
import pandas as pd
import subprocess
import os

from itertools import product
from datetime import datetime

from DataDrift import DataDrift
from PredDrift import PredDrift
from PerfDrift import PerfDrift
from DriftCommon import DriftScheduler


today_date = datetime.today().date()
today_date =  pd.to_datetime(sys.argv[1])   # 실행일자
today_weekday = today_date.weekday()

if today_weekday in [5,6]:
    print('Have some fun')
    pass
else:
    run_date = str(datetime.today().date())
    run_date =  sys.argv[1]   # 실행일자
    target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
    
    #PRED_RAW_APPLY DB 업데이트 --> 대시보드용
    update_pred_db = os.path.join('./src/drift/drift_packages','UpdatePredDB.py')
    subprocess.run(['python3', update_pred_db])
    
    '''
    DATA DRIFT | PRED DRIFT 용 결측 일자 탐색 --> for_data_pred_drift_missing_dates
    
    PERF DRIFT 용 결측 일자 탐색 --> for_perf_missing_dates
    '''
    scheduler = DriftScheduler(run_date)
    for_data_pred_drift_missing_dates = scheduler.get_data_pred_missing_dates()
    for_perf_missing_dates = scheduler.get_perf_missing_dates()
    for_perf_missing_dates_m1 = for_perf_missing_dates['M+1']
    for_perf_missing_dates_m4 = for_perf_missing_dates['M+4']

    # DATA & PRED DRIFT RESULT
    model_ls = ['DLN','DPRO']
    m_what_ls = ['M+1','M+4']
    objective = 'drift'


    data_drift_dfs = []
    pred_drift_dfs = []
    
    '''
    DATA DRIFT | PRED DRIFT 용 결측 일자 별로 Data Drift 와 Pred Drift 실행
    '''
    if len(for_data_pred_drift_missing_dates) > 0:
        for target_date in for_data_pred_drift_missing_dates:
            for combination in product(model_ls,m_what_ls):
                model = combination[0]
                m_what = combination[1]

                data_drift = DataDrift(model=model,m_what=m_what,today_date=target_date)
                data_drift_result = data_drift.post_process_data_drift()
                data_drift_dfs.append(data_drift_result)

                pred_drift = PredDrift(model=model,m_what=m_what,today_date=target_date,objective=objective)
                pred_drift_result = pred_drift.post_process_prdt_drift()
                pred_drift_dfs.append(pred_drift_result)

        for_upload_data_drift = pd.concat(data_drift_dfs).sort_values(['DATE','MODEL_NM'])
        for_upload_pred_drift = pd.concat(pred_drift_dfs).sort_values(['DATE','MODEL_NM'])
        dbh.save_data(for_upload_data_drift,'DRIFT_PRDT_DETAIL', target_db)
        dbh.save_data(for_upload_pred_drift,'DRIFT_PRDT_SUMMARY', target_db)
    else:
        pass

    print('Finished Data/Pred Drift')        

    # PERF DRIFT SUMMARY & DETAIL RESULT
    model_ls = ['DCMB','DENS','DPRO','DLN']
    m_what_ls = ['M+1','M+4']
    objective = 'drift'

    '''
    PERF DRIFT 용 결측 일자 별로 PerfDrift 실행
    
    --> 하위 모델이 있는 DCMB, DENS의 경우 get_perf_drift_detail_with_submodels 추가 실행
    '''
    for m_what in m_what_ls:
        target_missing_dates = for_perf_missing_dates[m_what]
        if len(target_missing_dates) > 0:
            for target_date in target_missing_dates:
                for model in model_ls:
                    perf_drift = PerfDrift(model=model,m_what=m_what,today_date=target_date,objective=objective)
                    perf_drift_summary_result = perf_drift.get_perf_drift_yn()
                    dbh.save_data(perf_drift_summary_result,'DRIFT_PERF_SUMMARY', target_db)
                    if model in ['DCMB','DENS']:
                        perf_drift_detail_result = perf_drift.get_perf_drift_detail_with_submodels()
                        dbh.save_data(perf_drift_detail_result,'DRIFT_PERF_DETAIL', target_db)
                    else:
                        pass
        else:
            pass
