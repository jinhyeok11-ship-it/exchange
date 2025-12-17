# -*- coding: utf-8 -*-
import pandas as pd
import sys
import dlp
import sys
import os
# sys.path.append('/'.join(os.getcwd().split('/')[:-1]))
from glob import glob
from datetime import datetime
from pandas.tseries.offsets import BDay 


sys.path.append('/project/work/')
import ac_preprocess_util as prep
import DBHelper_AC as dbh

#'''''''''''''''''''''''''''''''배치 걸때 재수정
# date="2023-06-23"
date = sys.argv[1]
#'''''''''''''''''''''''''''''''

fs=dlp.dataset_paths["PREP"]+'/data/fs/'
log=dlp.dataset_paths['LOG'] +'/opr/'+date+"/"+date+"/"

#'''''''''''''''''''''''''''''''배치 걸때 재수정
DONE=dlp.dataset_paths['PREP']+f"/data/prep/DONE{date}/"
# DONE=f"KSH_env/DONE{date}/"
#'''''''''''''''''''''''''''''''



IMP_VAR_META=dbh.select_data('IMP_VAR_META', dest=1)
IMP_VAR_META = IMP_VAR_META.sort_values(['VERSION_DATE','PRED_TARGET_POINT','VAR_NUMBER','VAR_NAME', 'UPDATE_DATE']).drop_duplicates(['VERSION_DATE','PRED_TARGET_POINT','VAR_NUMBER','VAR_NAME'], keep = 'last')

print(IMP_VAR_META.VERSION_DATE.iloc[-1])

df_features_flag_m1 = IMP_VAR_META[(IMP_VAR_META.VERSION_DATE == IMP_VAR_META.VERSION_DATE.iloc[-1])&(IMP_VAR_META.PRED_TARGET_POINT == 'M+1')]
df_features_flag_m4 = IMP_VAR_META[(IMP_VAR_META.VERSION_DATE == IMP_VAR_META.VERSION_DATE.iloc[-1])&(IMP_VAR_META.PRED_TARGET_POINT == 'M+4')]


#''''''''''''''''''''''''''''''' 배치 걸때 재수정
df_scaled=pd.read_csv(log+f"df_scaled_v{date}.csv",index_col=0)
# df_scaled=pd.read_csv(f"df_scaled_v{date}.csv",index_col=0)
#'''''''''''''''''''''''''''''''

df_input_20=df_scaled[df_features_flag_m1.sort_values('VAR_NUMBER').VAR_NAME.values].loc[:date]
df_input_80=df_scaled[df_features_flag_m4.sort_values('VAR_NUMBER').VAR_NAME.values].loc[:date]






# if '{}temp_df_input_{}_v{}.csv'.format(DONE, "M+1", date) in os.listdir(DONE):
#     os.remove('{}temp_df_input_{}_v{}.csv'.format(DONE, "M+1", date))

# if '{}temp_df_input_{}_v{}.csv'.format(DONE, "M+4", date) in os.listdir(DONE):
#     os.remove('{}temp_df_input_{}_v{}.csv'.format(DONE, "M+4", date))


os.rename('{}df_input_{}_v{}.csv'.format(DONE, "M+1", date), '{}temp_df_input_{}_v{}.csv'.format(DONE, "M+1", date))
os.rename('{}df_input_{}_v{}.csv'.format(DONE, "M+4", date), '{}temp_df_input_{}_v{}.csv'.format(DONE, "M+4", date))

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
    df_input_temp.to_csv('{}df_input_{}_v{}.csv'.format(DONE, m_what, date))
    



