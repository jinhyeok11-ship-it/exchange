import os
import sys
sys.path.insert(0,'./src/common')
sys.path.insert(0,'./src/drift/drift_packages')

import pandas as pd
from itertools import product 
import DBHelper_AC as dbh
from datetime import datetime
from PerfDrift import PerfDrift
from PredDrift import PredDrift
from DriftConditionCheck import DriftConditionDate

#date=datetime.today()

date = pd.to_datetime(sys.argv[1])   # 실행일자
df_cutoff_dest = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

'''

Drift Cutoff 산출하는 일자인지 판별
1. 뒤에서 세번째 금요일
2. 12월
'''

drift_standard_condition=DriftConditionDate(date)
is_third_friday = drift_standard_condition.is_third_friday_from_end()

if (date.month == 12) & (is_third_friday):
    drift_standard_run=True
else:
    drift_standard_run=False
    

model_ls = ['DLN','DPRO','DENS','DCMB']
m_what_ls = ['M+1','M+4']
objective = 'cutoff'

'''
1. Drift cutoff 재산출 일자일 경우 코드 실행
2. PerfDrift의 경우 전 모델에 실행 (DLN, DPRO,DENS,DCMB)
3. PredDrift의 경우 DLN, DPRO만 실행
'''

if drift_standard_run == True:
    cutoff_dates = [str(date.date())]
    for cutoff_date in cutoff_dates:
        cutoff_df = pd.DataFrame()

        for combination in product(model_ls,m_what_ls):

            model=combination[0]
            m_what=combination[1]

            perf_drift = PerfDrift(model=model,m_what=m_what,today_date=cutoff_date,objective=objective,df_cutoff_dest=df_cutoff_dest)
            perf_cutoff = perf_drift.format_cutoff()
            cutoff_df = pd.concat([cutoff_df,perf_cutoff],axis=0)
            if model in ['DLN','DPRO']:
                pred_drift = PredDrift(model=model,m_what=m_what,today_date=cutoff_date,objective=objective,df_cutoff_dest=df_cutoff_dest)
                pred_cutoff = pred_drift.format_cutoff()
                cutoff_df = pd.concat([cutoff_df,pred_cutoff],axis=0)

    dbh.save_data(cutoff_df,'DRIFT_ALL_CUTOFF',df_cutoff_dest)

else:
    pass