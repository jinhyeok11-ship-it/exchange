# -*- coding: utf-8 -*-
"""
####################################
       1. 라이브러리 임포트 및 function
####################################
"""

import sys
import os
import subprocess
import dlp
from glob import glob
import pandas as pd
import numpy as np
from tqdm import tqdm
import pandas as pd
import sys
import os
from pandas import ExcelWriter

import holidays
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay 
from pandas.tseries.offsets import MonthEnd, MonthBegin

## install datatable
subprocess.call(['pip', 'install', 'datatable'])
import datatable as dt

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh


## file indicator setting
indicator = 1
# save_target_db=1
save_target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

if save_target_db == 1:
    path_log = dlp.dataset_paths['LOG']
else:
    path_log = dlp.dataset_paths['LOG_D']
    

trade_folder_path = path_log + '/FX_TRADING/TRADE_RSLT'
simulation_folder_path = path_log + '/FX_TRADING/SIMULATION_RSLT'
    

############################################################################
# # 0 Check last upload file
# ###########################################################################
try:
    total_trade_rslt = pd.read_csv(trade_folder_path + '/TOTAL_TRADE_RSLT.csv', index_col =0, encoding = 'cp949')
    raw_trade_rslt = pd.read_csv(trade_folder_path + '/RAW_TOTAL_TRADE_RSLT.csv', index_col =0, encoding = 'cp949')
    
    last_update_date = sorted(set(total_trade_rslt['UPDATE_DATE']))[-1]
    last_update_date = pd.to_datetime(last_update_date).strftime('%Y-%m-%d')

except:
    last_update_date = '0000-00-00'
    total_trade_rslt = pd.DataFrame()
    raw_trade_rslt = pd.DataFrame()
    

############################################################################
# # 1. Trade preprocessing
# ###########################################################################

trade_upload_lst = [x.split('/')[-1] for x in sorted(glob(trade_folder_path + '/*')) if 'csv' not in x]
trade_upload_lst = [x for x in trade_upload_lst if x >= last_update_date]



daily_trade_raw = pd.DataFrame()

if len(trade_upload_lst) > 0:

    for upload_date in trade_upload_lst:
        ## Trade file path setting
        trade_path_lst = sorted(glob(trade_folder_path + f"/{upload_date}/*.csv"))
        file_count = len(trade_path_lst)
        print(f"Upload date : {upload_date}, # of csv files : {file_count}")
        dlp.logger.info(f"Upload date : {upload_date}, # of csv files : {file_count}")

        for trade_path in trade_path_lst:

            try:
                trade_df = pd.read_csv(trade_path, encoding='cp949')
            except:
                trade_df = pd.read_csv(trade_path)

            if len([x for x in trade_df.columns if 'Unnamed' in x]) > 0:
                trade_df = trade_df[[x for x in trade_df.columns if 'Unnamed' not in x]] # hardcorded

            daily_trade_raw = daily_trade_raw.append(trade_df)

    ############################################################################
    ## RAW를 df형태로
    ############################################################################
    
    need_var_lst = ['순번','계약 체결일','만기일자','[매도]통화 키', '[매입]통화 키', '[매도]금액', '[매입]금액', '결제환율'] # hardcorded
    need_var_lst_checked = [x for x in daily_trade_raw.columns.tolist() if x in need_var_lst]
    daily_trade = daily_trade_raw[need_var_lst_checked].copy()
    if '순번' not in need_var_lst_checked:
        daily_trade['순번'] = list(range(1, daily_trade.shape[0]+1))
        daily_trade_raw['순번'] = list(range(1, daily_trade.shape[0]+1))
        
    daily_trade = daily_trade[need_var_lst]
    

    daily_trade.columns = ['TRADE_ID','DATE','MA_DATE','SELL_CURRENCY_KEY', 'BUY_CURRENCY_KEY', 'SELL_AMOUNT', 'BUY_AMOUNT', 'TRADE_USDKRW'] # hardcorded
    daily_trade = daily_trade[(daily_trade['SELL_CURRENCY_KEY'] == 'USD') & (daily_trade['BUY_CURRENCY_KEY'] == 'KRW')] # hardcorded
    daily_trade = daily_trade.sort_values('DATE').reset_index(drop=True)
    daily_trade = daily_trade.drop_duplicates()

    ## 전처리
    to_num_vars = ['SELL_AMOUNT','BUY_AMOUNT','TRADE_USDKRW']
    for col in to_num_vars:
        daily_trade[col] = daily_trade[col].apply(lambda x:float(x.replace(',','')) if type(x) == str else x)

    daily_trade['TRADE_ID'] = daily_trade.index
    daily_trade['TARGET_MONTH'] = [pd.to_datetime(x).strftime('%Y-%m') for x in daily_trade['DATE']]
    daily_trade['UPDATE_DATE'] = datetime.now().strftime('%Y-%m-%d-%H:%M:%S')

    print(f'Before Preprocessing shape : {daily_trade_raw.shape}')
    print(f'After Preprocessing shape : {daily_trade.shape}')
    dlp.logger.info(f'Before Preprocessing shape : {daily_trade_raw.shape}')
    dlp.logger.info(f'After Preprocessing shape : {daily_trade.shape}')
    
    

    ############################################################################
    ## save combined file
    ############################################################################
    try:
        total_trade_rslt = total_trade_rslt.append(daily_trade).sort_values(['DATE','TRADE_ID','UPDATE_DATE']).drop_duplicates(['DATE','MA_DATE'],keep = 'first')
        raw_trade_rslt = raw_trade_rslt.append(daily_trade_raw).drop_duplicates(['순번','계약 체결일'])
        total_trade_rslt.to_csv(trade_folder_path + '/TOTAL_TRADE_RSLT.csv', encoding = 'cp949')
        raw_trade_rslt.to_csv(trade_folder_path + '/RAW_TOTAL_TRADE_RSLT.csv', encoding = 'cp949')
        print('File Save Complete')
        dlp.logger.info('File Save Complete')
    except:
        print('Columns not matching plz check save files')
        dlp.logger.info('Columns not matching plz check save files')

elif total_trade_rslt.shape[0] == 0:
    print('No_Trade Result File, plz upload trading result')
    dlp.logger.info('No_Trade Result File, plz upload trading result')
    
else:
    print('ALL DATA ALREADY UPDATE')
    dlp.logger.info('ALL DATA ALREADY UPDATE')

############################################################################
# # 2. Simulation 결과 처리 시작
# ###########################################################################



############################################################################
# # 2.1 Simulation History 생성
# ###########################################################################
try:
    past_history_record = pd.read_csv(simulation_folder_path + '/HISTORY_FILE.csv',index_col = 0)
    last_update_date = sorted(set(past_history_record['UPDATE_DATE']))[-1]
    last_update_date = pd.to_datetime(last_update_date).strftime('%Y-%m-%d')

except Exception as ERROR:
    print("Error:", ERROR)
    dlp.logger.info(ERROR)
    last_update_date = '0000-00-00'
    past_history_record = pd.DataFrame()

simulation_upload_lst = [x.split('/')[-1] for x in sorted(glob(simulation_folder_path + '/*')) if 'csv' not in x]
simulation_upload_lst = [x for x in simulation_upload_lst if x >= last_update_date]

simulation_history_df = pd.DataFrame()

if len(simulation_upload_lst) > 0:

    for upload_date in simulation_upload_lst:
        
        ############################################################################
        ## New simulation data upload
        ############################################################################
        
        simulation_path_lst = sorted(glob(simulation_folder_path + f"/{upload_date}/*.csv"))
        for simulation_path in simulation_path_lst:

            run_date = pd.to_datetime(simulation_path.split('/')[-2] + simulation_path.split('/')[-1].split('_')[-1].split('.csv')[0][5:])

            try:
                simulation_load_df = pd.read_csv(simulation_path, encoding = 'cp949')
            except:
                simulation_load_df = pd.read_csv(simulation_path)

            ## simulation hostory
            df_temp = simulation_load_df[['0_OPTION', '0_USER_INPUT']].copy().dropna()

            column_name = df_temp['0_OPTION'].values
            column_values = df_temp['0_USER_INPUT'].values

            simulation_history = pd.DataFrame(column_values.reshape(-1)).T
            simulation_history.columns = column_name

            simulation_history['Rebalancing'] = np.any([True if x in str(simulation_history['Rebalancing'].values[0]) else False for x in ['t','T']])
            simulation_history['FILE_PATH'] = simulation_path
            simulation_history['USE_YN'] = 'Y'
            simulation_history['UPDATE_DATE'] = datetime.now().strftime('%Y-%m-%d-%H:%M:%S')
            simulation_history = simulation_history.rename(columns = {'Today' : 'RUN_DATE', 'Target Date' : 'TARGET_MONTH', 'Rebalancing' : 'REBALANCING'})
            simulation_history['TARGET_MONTH'] = [x[:7] for x in simulation_history['TARGET_MONTH']]
            simulation_history['RUN_DATE'] = run_date
            simulation_history_df = simulation_history_df.append(simulation_history)
            
    print(f"MAKE simulation_history_df COM \nSIZE : {simulation_history_df.shape[0]}")
    dlp.logger.info(f"MAKE simulation_history_df COM \nSIZE : {simulation_history_df.shape[0]}")
    

    ############################################################################
    ## Combine History
    ############################################################################

    simulation_history_df = simulation_history_df.reset_index(drop=True)
    ## combine Past and New
    past_history_record = past_history_record.append(simulation_history_df)

    ## Drop_duplicates
    Duplitcates_by = past_history_record.columns[:-3].tolist()
    past_history_record = past_history_record.sort_values(Duplitcates_by + ['UPDATE_DATE']).drop_duplicates(Duplitcates_by, keep = 'last')
    print(f"Simulation hostory Duplicates COM by \n {Duplitcates_by}")
    dlp.logger.info(f"Simulation hostory Duplicates COM by \n {Duplitcates_by}")
    

    # Assuming past_history_record is the DataFrame containing the data
    past_history_record['RUN_DATE'] = pd.to_datetime(past_history_record['RUN_DATE'])
    past_history_record = past_history_record.sort_values(['TARGET_MONTH', 'REBALANCING', 'RUN_DATE'], ascending=[True, False, False])
    past_history_record = past_history_record.reset_index(drop=True)

    # Group by 'TARGET_MONTH' and 'REBALANCING', then assign 1 to the row with the highest 'RUN_DATE' in each group
    past_history_record['USE_YN'] = past_history_record.groupby(['TARGET_MONTH', 'REBALANCING'])['RUN_DATE'].rank(method = 'first',ascending=False)
    past_history_record['USE_YN'] = past_history_record['USE_YN'].apply(lambda x: 'Y' if x == 1 else 'N')
    past_history_record.loc[past_history_record['Total USD'].astype(int) == 1, 'USE_YN'] = 'N'

    ############################################################################
    ## updates hostory
    ############################################################################        
    past_history_record.to_csv(simulation_folder_path + '/HISTORY_FILE.csv')    
    

elif past_history_record.shape[0] == 0:
    past_history_record = pd.DataFrame()
    print('No Simulation Result File, plz Do Simulation')
    dlp.logger.info('No Simulation Result File, plz Do Simulation')
else:
    print('ALL SIMULATION HISTORY ALREADY UPDATE')    
    dlp.logger.info('ALL SIMULATION HISTORY ALREADY UPDATE')    
    

############################################################################
# # 2.2 파일 히스토리에 맞춰 Simulation 계산
# ###########################################################################
try:
    simulation_target_df = past_history_record[past_history_record['USE_YN'] == 'Y']
    if len(simulation_upload_lst + trade_upload_lst) >0:   
        try:
            simulation_monthly_total_saved = pd.read_csv(simulation_folder_path + '/SIMULATION_MONTHLY_TOTAL.csv',index_col = 0)
        except Exception as ERROR:
            print("Error:", ERROR)
            dlp.logger.info("Error:", ERROR)
            simulation_monthly_total_saved = pd.DataFrame()
        
        simulation_monthly_total = pd.DataFrame()
        for x in range(simulation_target_df.shape[0]):
            # import simulation info by history file
            simulation_info = simulation_target_df.iloc[x].copy()
            upload_date = simulation_info['RUN_DATE']
            rebalancing = simulation_info['REBALANCING']
            rebalancing_yn = ('Y' if rebalancing else 'N')
            simulation_path = simulation_info['FILE_PATH']
            simulation_amount = int(simulation_info['Total USD'])
            simulation_ym = simulation_info['TARGET_MONTH'][:7]

            ## import simulation rslt 
            try:
                simulation_df = pd.read_csv(simulation_path, encoding = 'cp949')
            except:
                simulation_df = pd.read_csv(simulation_path)

            simulation_dates_total = simulation_df[['3_BIZ_DATE', '4_W']].copy().rename(columns = {'3_BIZ_DATE' : 'DATE', '4_W' : 'WEEK'})
            if rebalancing_yn == 'Y':
                simulation_dates = simulation_dates_total[~simulation_dates_total['WEEK'].isin(['W1','W2'])]    
            else:
                simulation_dates = simulation_dates_total.copy()

            print(f"Rebalancing Y / N : {rebalancing_yn}")
            print(f"Simulation Target month : {simulation_ym} & {simulation_dates.shape[0]}Bdays")
            
            dlp.logger.info(f"Rebalancing Y / N : {rebalancing_yn}")
            dlp.logger.info(f"Simulation Target month : {simulation_ym} & {simulation_dates.shape[0]}Bdays")

            ## simulation result
            simulation_rslt = simulation_df[['2_TOTAL_RESULT','2_TOTAL_VALUE']].dropna()
            simulation_rslt = simulation_rslt.loc[[True if 'Vol' in x else False for x in simulation_rslt['2_TOTAL_RESULT']]]

            ### rslt preprocessing
            simulation_rslt['WEEK'] = [x.replace(' ', '_').split('_')[0] for x in simulation_rslt['2_TOTAL_RESULT']]
            simulation_rslt['WEEKLY_VOL'] = [float(x.strip("$")) for x in simulation_rslt['2_TOTAL_VALUE']]
            simulation_rslt = simulation_rslt.drop(['2_TOTAL_RESULT', '2_TOTAL_VALUE'], axis = 1)
            simulation_rslt = pd.merge(simulation_rslt, simulation_dates.groupby('WEEK').count().reset_index(), how = 'left', on = 'WEEK')
            simulation_rslt = simulation_rslt.rename(columns = {'DATE' : 'BDAYS'})
            simulation_rslt['DAILY_VOL'] = simulation_rslt['WEEKLY_VOL'] // simulation_rslt['BDAYS']
            simulation_rslt['DAILY_VOL_MOD'] = simulation_rslt['WEEKLY_VOL'] % simulation_rslt['BDAYS']

            simulation_daily_df = simulation_dates.copy()
            simulation_daily_df['EVENLY_VOL'] = simulation_amount//simulation_dates.shape[0]
            simulation_daily_df['EVENLY_VOL'].iloc[-1]  =  simulation_daily_df['EVENLY_VOL'].iloc[-1] + simulation_amount%simulation_dates.shape[0]
            simulation_daily_df = pd.merge(simulation_daily_df, simulation_rslt[['WEEK', 'DAILY_VOL']], how = 'left', on = 'WEEK')
            simulation_daily_df = simulation_daily_df.rename(columns = {'DAILY_VOL': 'WEIGHTED_VOL'})
            simulation_daily_df = simulation_daily_df.apply(lambda x: x.astype(float) if x.dtype !='O' else x )
            
            
            if rebalancing_yn == 'Y':
                try:
                    prior_rslt = simulation_monthly_total[(simulation_monthly_total['TARGET_MONTH'] == simulation_ym) & (simulation_monthly_total['REBALANCING_YN'] == 'N')].copy()
                except:
                    prior_rslt = pd.DataFrame()
                    
                if prior_rslt.shape[0] > 0:
                    rebalancing_n_rslt = simulation_monthly_total[simulation_monthly_total['WEEK'].isin(['W1','W2'])].copy()
                    simulation_daily_df = rebalancing_n_rslt.append(simulation_daily_df)
                else:
                    simulation_daily_df = pd.merge(simulation_dates_total, simulation_daily_df,how = 'left', on = ['DATE', 'WEEK']).fillna(0)
                    
            simulation_daily_df['TARGET_MONTH'] = simulation_ym
            simulation_daily_df['REBALANCING_YN'] = rebalancing_yn
            simulation_daily_df['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d-%H:%M:%S')
            simulation_daily_df['RSLT_ID'] = list(range(simulation_monthly_total.shape[0]+1,simulation_monthly_total.shape[0]+simulation_daily_df.shape[0]+1))
            simulation_daily_df = simulation_daily_df[['RSLT_ID', 'TARGET_MONTH','REBALANCING_YN', 'DATE', 'WEEK','EVENLY_VOL', 'WEIGHTED_VOL', 'UPDATE_DATE']]            
            
            ## combine monthly result
            simulation_monthly_total = simulation_monthly_total.append(simulation_daily_df)

        
        ## REBALANCING_YN == 'Y' 조정
        count_df = simulation_monthly_total.groupby('TARGET_MONTH').nunique()
        rebalancing_included = count_df[count_df['REBALANCING_YN'] > 1].index.tolist()

        for target_month in rebalancing_included:
            temp = simulation_monthly_total[simulation_monthly_total['TARGET_MONTH'] == target_month].copy()
            temp.loc[(temp['REBALANCING_YN'] == 'Y'), 'EVENLY_VOL'] = temp.loc[(temp['REBALANCING_YN'] == 'N'), 'EVENLY_VOL'].values
            temp.loc[(temp['REBALANCING_YN'] == 'Y'), 'WEIGHTED_VOL'] = temp.loc[(temp['REBALANCING_YN'] == 'N'), 'WEIGHTED_VOL'].values
            temp['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d-%H:%M:%S')
            simulation_monthly_total = simulation_monthly_total.append(temp)

        simulation_monthly_total = simulation_monthly_total.append(simulation_monthly_total_saved)
        simulation_monthly_total = simulation_monthly_total.sort_values(['TARGET_MONTH', 'REBALANCING_YN', 'DATE', 'UPDATE_DATE']).drop_duplicates(['TARGET_MONTH', 'REBALANCING_YN', 'DATE'], keep = 'last')        
        
        
        ## 일별 균등배분 -> 주차별 균등배분으로 변경 (2024/06/04)
        for is_yn in ['N', 'Y']:
            for yearmonth in simulation_monthly_total['TARGET_MONTH'].unique().tolist():
                print(is_yn, yearmonth)
                tmp = simulation_monthly_total[(simulation_monthly_total['REBALANCING_YN'] == is_yn)&(simulation_monthly_total['TARGET_MONTH'] == yearmonth)]

                if (yearmonth >= '2023-10') & (tmp.shape[0] > 0):
                    monthly_quantity = tmp['EVENLY_VOL'].sum()
                    week_days_list = tmp.groupby('WEEK')['WEEK'].count().tolist()

                    print(monthly_quantity, week_days_list)

                    simulation_monthly_total.loc[(simulation_monthly_total['REBALANCING_YN'] == is_yn) &\
                                                 (simulation_monthly_total['TARGET_MONTH'] == yearmonth), 'EVENLY_VOL'] = week_days_list[0] * [monthly_quantity / 4 / week_days_list[0]] +\
                                                                                                                          week_days_list[1] * [monthly_quantity / 4 / week_days_list[1]] +\
                                                                                                                          week_days_list[2] * [monthly_quantity / 4 / week_days_list[2]] +\
                                                                                                                          week_days_list[3] * [monthly_quantity / 4 / week_days_list[3]] 
                else:
                    pass  

        ## Save append file
        simulation_monthly_total.to_csv(simulation_folder_path + '/SIMULATION_MONTHLY_TOTAL.csv', encoding='cp949')
        
    else:
        print('Monthly Simulation Cal : Nothing to update')
        dlp.logger.info('Monthly Simulation Cal : Nothing to update')
        try:
            simulation_monthly_total = pd.read_csv(simulation_folder_path + '/SIMULATION_MONTHLY_TOTAL.csv',index_col = 0)
        except Exception as ERROR:
            print("Error:", ERROR)
            dlp.logger.info(ERROR)
            
except Exception as ERROR:
    print("Error:", ERROR)
    dlp.logger.info(ERROR)
    


############################################################################
# # 3. 시뮬레이션과 실적 결합
# ###########################################################################   

try:

    dtarget_df = dbh.select_data('DTARGET',1)
    dtarget_df['USDKRW_RATE_SHIFT'] = dtarget_df['USDKRW_RATE'].shift(-1).fillna(method = 'ffill')

    ## Combined simulation and trade
    simulation_monthly_total = simulation_monthly_total.sort_values(['TARGET_MONTH', 'REBALANCING_YN' , 'DATE','WEEK','UPDATE_DATE']).drop_duplicates(['TARGET_MONTH', 'REBALANCING_YN' , 'DATE','WEEK'], keep='last')
    daily_trade_rslt = total_trade_rslt.groupby(['TARGET_MONTH', 'DATE']).agg({'SELL_AMOUNT': 'sum', 'BUY_AMOUNT': 'sum', 'TRADE_USDKRW' : 'mean'}).reset_index()

    combined_df = pd.merge(simulation_monthly_total,daily_trade_rslt, how = 'left', on = ['TARGET_MONTH', 'DATE'])
    combined_df = pd.merge(combined_df,dtarget_df[['DATE', 'USDKRW_RATE', 'USDKRW_RATE_SHIFT']], how = 'left', on ='DATE')
    
    
    combined_df = combined_df[['TARGET_MONTH', 'REBALANCING_YN', 'DATE','WEEK','EVENLY_VOL', 'WEIGHTED_VOL','SELL_AMOUNT', 'BUY_AMOUNT', 'TRADE_USDKRW', 'USDKRW_RATE', 'USDKRW_RATE_SHIFT']]
    combined_df = combined_df.fillna(0)

    ############################################################################
    ## cal monthly_perform
    ## 계산한 결과가 DB랑 다를때만 새로 적재함
    ############################################################################
    monthly_perform_df = combined_df.copy()
    monthly_perform_df['EVENLY_PERFORM'] = monthly_perform_df['EVENLY_VOL']*monthly_perform_df['USDKRW_RATE_SHIFT']
    monthly_perform_df['WEIGHTED_PERFOEM'] = monthly_perform_df['WEIGHTED_VOL']*monthly_perform_df['USDKRW_RATE_SHIFT']
    monthly_perform_df = monthly_perform_df.groupby(['TARGET_MONTH', 'REBALANCING_YN'])[['BUY_AMOUNT', 'EVENLY_PERFORM','WEIGHTED_PERFOEM','EVENLY_VOL']].sum().reset_index()
    monthly_perform_df = monthly_perform_df.rename(columns = {'BUY_AMOUNT' : 'TRADE_PERFORM','EVENLY_VOL':'MONTHLY_VOL'})

    target_month_list = sorted(monthly_perform_df['TARGET_MONTH'].unique())

    month_df = pd.DataFrame()
    for month in target_month_list:
        view_start = pd.to_datetime(month) + relativedelta(months = 1) 
        view_end = pd.to_datetime(month) + relativedelta(months = 7)
        view_month = pd.date_range(view_start, view_end, freq = 'M').strftime('%Y-%m').tolist()
        temp_df = pd.DataFrame(view_month)
        temp_df['TARGET_MONTH'] = month
        temp_df.columns = ['VIEW_MONTH', 'TARGET_MONTH']
        month_df = month_df.append(temp_df)


    monthly_perform_df = pd.merge(monthly_perform_df,month_df, how ='left', on ='TARGET_MONTH')
    monthly_perform_df = monthly_perform_df[['TARGET_MONTH', 'VIEW_MONTH', 'REBALANCING_YN', 'TRADE_PERFORM', 'EVENLY_PERFORM', 'WEIGHTED_PERFOEM','MONTHLY_VOL']]

    ## Cal P&L
    monthly_perform_df['P_L'] = monthly_perform_df['WEIGHTED_PERFOEM'] -  monthly_perform_df['EVENLY_PERFORM']
    
    monthly_perform_df = monthly_perform_df[['TARGET_MONTH','VIEW_MONTH','REBALANCING_YN','TRADE_PERFORM','EVENLY_PERFORM','WEIGHTED_PERFOEM','P_L','MONTHLY_VOL']]
    combined_df = combined_df[['TARGET_MONTH','REBALANCING_YN','DATE','WEEK','EVENLY_VOL','WEIGHTED_VOL','SELL_AMOUNT','BUY_AMOUNT','TRADE_USDKRW','USDKRW_RATE','USDKRW_RATE_SHIFT']]


    ############################################################################
    ## SAVE to DB
    ## 계산한 결과가 DB랑 다를때만 새로 적재함
    ############################################################################

    TRADE_RSLT = dbh.select_data('TRADE_RSLT', save_target_db)
    SIMULATION_MONTHLY_RSLT = dbh.select_data('SIMULATION_MONTHLY_RSLT', save_target_db)

    TRADE_RSLT = TRADE_RSLT.drop(['VALUE_ID','UPDATE_DT'],axis = 1)[combined_df.columns]
    SIMULATION_MONTHLY_RSLT = SIMULATION_MONTHLY_RSLT.drop(['VALUE_ID','UPDATE_DT'],axis = 1)[monthly_perform_df.columns]
    
    comb_org=combined_df.copy(deep=True)
    
    combined_df['REBALANCING_YN']='Y'
    combined_df=combined_df.drop_duplicates()
    
    if ((TRADE_RSLT.shape[0] == 0) or (SIMULATION_MONTHLY_RSLT.shape[0] ==0)):
        dbh.truncate_data('TRADE_RSLT',save_target_db)
        dbh.truncate_data('SIMULATION_MONTHLY_RSLT',save_target_db)
        
        dbh.save_data(combined_df,'TRADE_RSLT', save_target_db)
        dbh.save_data(monthly_perform_df,'SIMULATION_MONTHLY_RSLT', save_target_db)
        
        print('DB empty')
        dlp.logger.info('DB empty')
        
    elif (TRADE_RSLT.equals(combined_df)==False) & (SIMULATION_MONTHLY_RSLT.equals(monthly_perform_df)==False): #column drop 하는거 수정해야 - 별로 안중요
        dbh.truncate_data('TRADE_RSLT',save_target_db)
        dbh.truncate_data('SIMULATION_MONTHLY_RSLT',save_target_db)
        
        dbh.save_data(combined_df,'TRADE_RSLT', save_target_db)
        dbh.save_data(monthly_perform_df,'SIMULATION_MONTHLY_RSLT', save_target_db)
        
        print('replace DB')
        pass
    else:
        print('DB and result are same')
        dlp.logger.info('DB and result are same')
        
except Exception as ERROR:
    print("Error:", ERROR)    
    dlp.logger.info(ERROR)
