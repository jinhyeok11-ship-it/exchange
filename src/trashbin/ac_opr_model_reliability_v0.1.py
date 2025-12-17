
import subprocess
subprocess.check_output(['python3', 'ac_opr_model_reliability_unzip.py'])

import sys
sys.path.append('mr_packages')
import get_stats_result as gstats
from data_management import GetPreprocessedData
from volatility_analysis import VolatilityAnalysis,MarketVolatilityAnalysis,ModelVolatilityAnalysis,TargetVolatilityAnalysis
from volatility_summary import volatility_summary

import pandas as pd
from datetime import datetime
from dateutil.relativedelta import relativedelta
import numpy as np
import sqlite3

import get_required_data
import DBHelper_AC as dbh


today_datetime=datetime.now()
today_date=today_datetime.date() 
today_date_str=str(today_date)
today_gpd=GetPreprocessedData(today_date)

vmt=today_gpd.return_vmt()
std_preprocessed_data=today_gpd.return_std_preprocessed_data()
cluster_df=gstats.cluster_twice(std_preprocessed_data,vmt)

bulk_df=today_gpd.return_bulk_df()
model_data=today_gpd.return_model_input_df()
target_data=today_gpd.return_target_df()

market_vol=MarketVolatilityAnalysis(bulk_df,target_data,cluster_df)
market_vol_res=market_vol.market_vol_analysis_concat()

model_vol=ModelVolatilityAnalysis(bulk_df,model_data,target_data,cluster_df)
model_vol_res=model_vol.model_vol_analysis_concat()

target_vol=TargetVolatilityAnalysis(target_data)
target_vol_res=target_vol.get_current_vol_status()

vol_sum=volatility_summary(market_vol_res,model_vol_res)

merged_summary=target_vol_res.merge(vol_sum,how='left',left_index=True,right_index=True)

today_date_str_replace=today_date_str.replace('-','_')
merged_summary=target_vol_res.merge(vol_sum,how='left',left_index=True,right_index=True)
merged_summary=merged_summary[['model','in_model_clusters','volatile']].reset_index()

merged_summary.columns=['DATE','MODEL_VOL','IN_MODEL_MARKET_VOL','TARGET_VOL_RATE']
merged_summary["DATE"]=pd.to_datetime(merged_summary['DATE'].values[0]).date()

merged_summary['DLY_SIGNAL']=VolatilityAnalysis.signal_criteria(merged_summary)

#1 적재 db
dbh.save_data(merged_summary, 'MODEL_RELIABILITY_DLY', 1)

#2 최종 db
#기준일로부터 최근 10일치 산출
date_info=list(bulk_df.index)
merged_summary_index=date_info.index(merged_summary.loc[0,'DATE'])+1
merged_summary_index_10d=merged_summary_index-10
date_info_list=[i.date() for i in date_info[merged_summary_index_10d:merged_summary_index]]

wanted_start_date=str(date_info_list[0])
wanted_end_date=str(date_info_list[-1])

filtered_df=dbh.select_data('MODEL_RELIABILITY_DLY', 1,between_field_nm='DATE', DATE_START = wanted_start_date, DATE_END = wanted_end_date)
filtered_df=filtered_df.sort_values(['DATE','UPDATE_DATE']).drop_duplicates(subset=['DATE'],keep='last')

signal_sum=filtered_df['DLY_SIGNAL'].sum()
if signal_sum >= 3:
    fnl_signal=1
else:
    fnl_signal=0

final_df=pd.DataFrame({
    'DATE':wanted_end_date,
    'SIGNAL_SUM':signal_sum,
    'FNL_SIGNAL':fnl_signal
},index=[0])

dbh.save_data(final_df, 'MODEL_RELIABILITY_FNL', 1)