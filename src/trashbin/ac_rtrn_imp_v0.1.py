# -*- coding: utf-8 -*-
"""
##########################
   1. 라이브러리 임포트
##########################
"""

import sys
import os
from glob import glob
import pandas as pd
import numpy as np
import dlp
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import stats
from datetime import datetime as dt
from pandas.tseries.offsets import BDay
sys.path.append('/project/work/')
import ac_preprocess_util as prep
import DBHelper_AC as dbh
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_log_error
def mean_absolute_percentage_error(y_test, y_pred):
    return np.mean(np.abs((y_test - y_pred) / y_test)) * 100
from sklearn.metrics import r2_score
from scipy import stats

from sklearn.neighbors import KernelDensity
from scipy.integrate import nquad
from datetime import datetime
from datetime import timedelta


##########################################################
def date_range_for_quarter(year, quarter):
    if quarter < 1 or quarter > 4:
        raise ValueError("Quarter must be between 1 and 4.")

    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 2

    start_date = datetime(year, start_month, 1)
    if end_month == 12:
        end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
    else:
        end_date = datetime(year, end_month + 1, 1) - timedelta(days=1)

    return start_date.date(), end_date.date()

def check_quarter_for_range(date):
    year=date.year
    for i in [1,2,3,4]:
        start,end = date_range_for_quarter(year, i)
        if (date >= start) & (date <= end):
            break
    return (year,i)

def generate_date_list(start_date,end_date):
    date_range=pd.date_range(start=start_date,end=end_date)
    date_list=date_range.to_list()
    return date_list
##########################################################



"""
######################################
   2. Flag = 1로 맵핑된 변수 불러오기
######################################
"""

today = sys.argv[1]

target_db = 1

df_features_flag_m1 = pd.read_csv(glob(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1] + '/df_features_flag_m1.csv')[0])
df_features_flag_m4 = pd.read_csv(glob(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1] + '/df_features_flag_m4.csv')[0])

df_features_flag_m1 = df_features_flag_m1[df_features_flag_m1.FLAG == 1]
df_features_flag_m4 = df_features_flag_m4[df_features_flag_m4.FLAG == 1]

df_features_flag_m1 = df_features_flag_m1.sort_values('Coef_abs', ascending=False)
df_features_flag_m4 = df_features_flag_m4.sort_values('Coef_abs', ascending=False)

"""
##############################################################
       3. 이번 주에 Flag = 1로 맵핑된 변수 DB 메타에 적재         
##############################################################
"""

df_features_m1 = df_features_flag_m1[['Field']].rename(columns = {'Field':'VAR_NAME'})
df_features_m1['VERSION_DATE'] = today
df_features_m1['PRED_TARGET_POINT'] = 'M+1'
df_features_m1 = df_features_m1.reset_index(drop=True).reset_index().rename(columns={'index':'VAR_NUMBER'})

df_features_m4 = df_features_flag_m4[['Field']].rename(columns = {'Field':'VAR_NAME'})
df_features_m4['VERSION_DATE'] = today
df_features_m4['PRED_TARGET_POINT'] = 'M+4'
df_features_m4 = df_features_m4.reset_index(drop=True).reset_index().rename(columns={'index':'VAR_NUMBER'})

df_features = pd.concat([df_features_m1, df_features_m4], axis=0)[['VERSION_DATE', 'PRED_TARGET_POINT',
                                                                   'VAR_NUMBER', 'VAR_NAME']]

###### 2024-01-08 추가
IMP_VAR_META = dbh.select_data('IMP_VAR_META', dest=target_db) #최근 IMP_VAR_META 로드
last_version_date=IMP_VAR_META['VERSION_DATE'].iloc[-1] #마지막 version date 확인
if today!=last_version_date: #today가 version date와 다를 경우, 새로 저장함
    dbh.save_data(df_features, 'IMP_VAR_META', dest=target_db)
    IMP_VAR_META = dbh.select_data('IMP_VAR_META', dest=target_db) #새롭게 저장한 IMP_VAR_META를 다시 로드
else: #today가 version date와 같을 경우, 최근 IMP_VAR_META 그대로 사용
    pass

###### 2024-01-08 추가 (아래 기존내용)
# dbh.save_data(df_features, 'IMP_VAR_META', dest=target_db)
# IMP_VAR_META = dbh.select_data('IMP_VAR_META', dest=target_db)
######

"""
################################################################
        4. 이번 주에 Flag = 1로 맵핑된 변수의 시계열 DB 적재    
################################################################
"""


today_quarter=check_quarter_for_range(pd.to_datetime(today).date())

quarter_start_date,quarter_end_date=date_range_for_quarter(today_quarter[0],today_quarter[1])
quarter_date_list=generate_date_list(quarter_start_date,quarter_end_date)
quarter_last_friday=[i for i in quarter_date_list if i.weekday()==4][-1]

if today==quarter_last_friday:
    df_scaled_20 = sorted(glob(dlp.dataset_paths['PREP']+f'/data/fs/*/{20}_df_scaled_before_cleaned_v*.csv'))[-1]
    df_scaled_80 = sorted(glob(dlp.dataset_paths['PREP']+f'/data/fs/*/{80}_df_scaled_before_cleaned_v*.csv'))[-1]

    df_scaled_20 = datatable.fread(df_scaled_20).to_pandas().rename(columns = {'Date' : 'DATE'}).set_index('DATE')
    df_scaled_80 = datatable.fread(df_scaled_80).to_pandas().rename(columns = {'Date' : 'DATE'}).set_index('DATE')

    m1_columns = df_scaled_20.columns.tolist()
    m4_columns = df_scaled_80.columns.tolist()
    m4_only_columns = [x for x in m4_columns if x not in m1_columns]

    df_scaled_sota = pd.merge(df_scaled_20, df_scaled_80[m4_only_columns], how = 'left', left_index = True, right_index = True)
    
else:
    df_scaled_sota = sorted(glob(dlp.dataset_paths["LOG"]+'/opr/*/*/df_scaled*'))[-1]
    df_scaled_sota = pd.read_csv(df_scaled_sota, index_col=0)

IMP_VAR_META_M1 = IMP_VAR_META[(IMP_VAR_META.VERSION_DATE == today)&(IMP_VAR_META.PRED_TARGET_POINT == 'M+1')]
IMP_VAR_META_M4 = IMP_VAR_META[(IMP_VAR_META.VERSION_DATE == today)&(IMP_VAR_META.PRED_TARGET_POINT == 'M+4')]

df_m1_today = df_scaled_sota[IMP_VAR_META_M1.sort_values('VAR_NUMBER').VAR_NAME.values].loc[:today]
df_m4_today = df_scaled_sota[IMP_VAR_META_M4.sort_values('VAR_NUMBER').VAR_NAME.values].loc[:today]

df_m1_today.columns = list(map(lambda x: f"VAR_{x+1}", IMP_VAR_META_M1.sort_values('VAR_NUMBER').VAR_NUMBER.values))
df_m4_today.columns = list(map(lambda x: f"VAR_{x+1}", IMP_VAR_META_M4.sort_values('VAR_NUMBER').VAR_NUMBER.values))

df_m1_today = df_m1_today.reset_index().rename(columns={'Date':'DATE'})
df_m4_today = df_m4_today.reset_index().rename(columns={'Date':'DATE'})

dbh.truncate_data('IMP_VAR_M1', dest=target_db)
dbh.truncate_data('IMP_VAR_M4', dest=target_db)

dbh.save_data(df_m1_today, 'IMP_VAR_M1', dest=target_db)
dbh.save_data(df_m4_today, 'IMP_VAR_M4', dest=target_db)


"""
################################################################
        5. 라이브러리 임포트 (23.07.05 추가 업데이트)    
################################################################
"""

import pandas as pd
import sys
import dlp
import sys
import os
# sys.path.append('/'.join(os.getcwd().split('/')[:-1]))
import DBHelper_AC as dbh
from glob import glob
from datetime import datetime
from pandas.tseries.offsets import BDay 


"""
#################################
         6. 경로 설정
#################################
"""

fs=dlp.dataset_paths["PREP"]+'/data/fs/'
log=dlp.dataset_paths['LOG'] +'/opr/'+today+"/"+today+"/"
DONE=dlp.dataset_paths['PREP']+f"/data/prep/DONE{today}/"


"""
#########################################################################
         7. (위에서) 이번 주 버전으로 적재시킨 변수 DB 메타 불러오기
#########################################################################
"""

IMP_VAR_META=dbh.select_data('IMP_VAR_META', dest=1)
IMP_VAR_META = IMP_VAR_META.sort_values(['VERSION_DATE','PRED_TARGET_POINT','VAR_NUMBER','VAR_NAME', 'UPDATE_DATE']).drop_duplicates(['VERSION_DATE','PRED_TARGET_POINT','VAR_NUMBER','VAR_NAME'], keep = 'last')


print(IMP_VAR_META.VERSION_DATE.iloc[-1])

df_features_flag_m1 = IMP_VAR_META[(IMP_VAR_META.VERSION_DATE == IMP_VAR_META.VERSION_DATE.iloc[-1])&(IMP_VAR_META.PRED_TARGET_POINT == 'M+1')]
df_features_flag_m4 = IMP_VAR_META[(IMP_VAR_META.VERSION_DATE == IMP_VAR_META.VERSION_DATE.iloc[-1])&(IMP_VAR_META.PRED_TARGET_POINT == 'M+4')]


"""
##################################################################
         8. 해당 변수 DB에 알맞는 일별 중요변수 시계열 가져오기
##################################################################
"""


df_scaled=pd.read_csv(log+f"df_scaled_v{today}.csv",index_col=0)


df_input_20=df_scaled[df_features_flag_m1.sort_values('VAR_NUMBER').VAR_NAME.values].loc[:today]
df_input_80=df_scaled[df_features_flag_m4.sort_values('VAR_NUMBER').VAR_NAME.values].loc[:today]



"""
##########################################################
         9. 기존 Daily Path 시계열 이름 바꿔서 저장
##########################################################
"""


os.rename('{}df_input_{}_v{}.csv'.format(DONE, "M+1", today), '{}temp_df_input_{}_v{}.csv'.format(DONE, "M+1", today))
os.rename('{}df_input_{}_v{}.csv'.format(DONE, "M+4", today), '{}temp_df_input_{}_v{}.csv'.format(DONE, "M+4", today))


"""
###################################################
         10. 신규 시계열 Daily Path에 저장
###################################################
"""
###### 2024-01-08 추가 
m_what_lst = ['M+1', 'M+4']
df_input_lst = [df_input_20, df_input_80]
for idx, m_what in enumerate(m_what_lst):
    shift = 20 if m_what == 'M+1' else 80
    df_input_temp = df_input_lst[idx].copy()
    df_input_temp = df_input_temp.loc[~df_input_temp.index.duplicated(keep='last')]
    df_input_temp.index = pd.to_datetime(df_input_temp.index)
    for col in df_input_temp.columns:    
        df_input_temp[col] = prep.gaussian_replace(df_input_temp, col, replace_na = True, apply_diff = True)
        df_input_temp[col] = prep.gaussian_replace(df_input_temp, col, replace_na = True, apply_diff = False)            
    df_input_temp.to_csv('{}df_input_{}_v{}.csv'.format(DONE, m_what, today))

    
###### 2024-01-08 추가 (아래 기존내용)
# df_input_20.to_csv('{}df_input_{}_v{}.csv'.format(DONE, "M+1", today))
# df_input_80.to_csv('{}df_input_{}_v{}.csv'.format(DONE, "M+4", today))
