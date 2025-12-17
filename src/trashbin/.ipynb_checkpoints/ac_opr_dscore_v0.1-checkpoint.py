# -*- coding: utf-8 -*-
"""
#######################################
#         1. 라이브러리 임포트        #
#######################################
"""

import dlp
import DBHelper_AC as dbh
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from datetime import datetime
import sys
from pandas.tseries.offsets import BDay
from glob import glob

"""
####################################
#         2. 주요 인자 설정        #
####################################
"""

weights = [i/100 for i in range(21, 80)]
sights = [3,4,5,6,7,8]
res_dict = dict()
df_dict = dict()
target_db = 1
today = sys.argv[1]

chemvix_table = 'CV_DAILY_SUMM_ABS'
performance_table = 'PERFORMANCE_TABLE'
market_table = 'MARKET_PRED_RSLT'

"""
#########################################
#     3. DB 테이블 Load                 #
#        > ChemVIX 테이블               #
#        > 일별 성능 테이블             #
#        > 시장 변동성 테이블           #
#########################################
"""

ChemVIX_res = dbh.select_data(chemvix_table, dest=target_db).drop_duplicates('VIEW_DATE', keep='last').set_index('VIEW_DATE')
performance_df = dbh.select_data(performance_table, dest=target_db)
market_df = dbh.select_data(market_table, dest=target_db)


market_df =  market_df[market_df.MODEL_ID==sorted(market_df.MODEL_ID.unique())[-1]].sort_values('UPDATE_DATE').drop_duplicates('PRED_TARGET_DATE', keep='last').sort_values('PRED_TARGET_DATE').set_index('PRED_TARGET_DATE')[['SIGNAL', 'SIGNAL_DESC']]

performance_df = performance_df.sort_values('TARGET_DATE_FROM').drop_duplicates('TARGET_DATE_FROM', keep='last').set_index('TARGET_DATE_FROM')[['MAE', 'RMSE', 'CORR','RMSLE', 'MAPE']]
market_df = pd.concat([market_df, performance_df], axis=1, join='inner')

market_df['추세정확도'] =  (1 + market_df['CORR'])/2*100
market_df['CV_TOTAL'] = ChemVIX_res.loc[market_df.index]['TOTAL_SCORE'].values

"""
###########################
#    4. 저장 경로 설정    #
###########################
"""

save_path = dlp.dataset_paths['AML'] + '/SCORE/'
save_path2 = dlp.dataset_paths['LOG'] + '/SCORE/'
if not os.path.exists(save_path):
    os.makedirs(save_path)
if not os.path.exists(save_path2):
    os.makedirs(save_path2)

save_path3 = dlp.dataset_paths['AML'] + '/SCORE/RTRN'
save_path4 = dlp.dataset_paths['LOG'] + '/SCORE/RTRN'
if not os.path.exists(save_path3):
    os.makedirs(save_path3)
if not os.path.exists(save_path4):
    os.makedirs(save_path4)

save_path = dlp.dataset_paths['AML'] + '/SCORE/THRSHLD'
save_path2 = dlp.dataset_paths['LOG'] + '/SCORE/THRSHLD'
if not os.path.exists(save_path):
    os.makedirs(save_path)
if not os.path.exists(save_path2):
    os.makedirs(save_path2)

"""
##################################################################################
#                                                                                #
#    5. 종합 활용 점수 산출                                                      #
#       (1) 비어있는 Quarter에 대하여 산출 진행                                  #
#       (2) ChemVIX와 시장 변동성 점수를 가중합성하여 활용점수 산출              #
#       (3) 합성 가중치를 Grid Search 방법으로 탐색하여 전역최적해 산출          #
#       (4) 최적 기준: 주어진 가중치 pool에서 Precision을 최대화                 #
#       (5) 제약 조건: 활용률은 80% 이상  (미사용 시그널이 전체의 20% 이하)      #
#                                                                                #
#       * Precision이란?                                                         #
#           --> 시그널이 "활용"일 때, 상관계수가 양수인 비율                     #
#                                                                                #
##################################################################################
"""

SCORE_PRED_RSLT = dbh.select_data('SCORE_PRED_RSLT', dest=target_db)
init_dates = list(map(lambda x: str(x - BDay(0))[:10], pd.date_range(start='2020-10-07', end=today, freq='Q-DEC')))
empty_Q_lst = sorted(set(init_dates).difference(list(map(lambda x: x.split('/')[-1], sorted(glob(dlp.dataset_paths['AML'] + '/SCORE/THRSHLD/*'))))))

for quarter in empty_Q_lst:
    
    df_global_exp = market_df.copy()
    df_global = market_df.loc[:quarter]
    
    save_path_daily = save_path3 + '/' + quarter
    save_path_daily_log = save_path4 + '/' + quarter
    
    if not os.path.exists(save_path_daily):
        os.makedirs(save_path_daily)
    if not os.path.exists(save_path_daily_log):
        os.makedirs(save_path_daily_log)
    
    for sight in sights:
        for w1 in tqdm(weights):
            for w2 in weights:
                if w1+w2 >= 1: continue;
                chgrt_score = np.inf
                threshold_score = np.inf
                w3 = 1 - w1 - w2

                if (w1 < 0.21) or (w2 < 0.21) or (w3 < 0.21) : continue;
                
                df = df_global.copy().iloc[:-4]
                
                df['SIGNAL'] =  df['SIGNAL'].apply(lambda x: -0.5 if int(x) == 0 else x)
                
                lst = []
                for idx in df['SIGNAL'].rolling(sight).mean().index:
                    lst.append(1 - (df['SIGNAL'].rolling(sight).mean().loc[idx] + 1)/2)

                df['시장_4주_점수'] = lst
                df['시장_1주_점수'] = df['SIGNAL'].apply(lambda x: 0 if int(x) == 1 else 0.5 if x == -0.5 else 1)

                cv_lst = []
                df['ChemVIX_점수'] = df['CV_TOTAL'].apply(lambda x: float(x)/100)

                #df['추세정확도'] = df['추세정확도'].apply(lambda x: float(x.split('%')[0]))
                df = df.bfill()

                total = w1*df['시장_4주_점수'] + w2*df['시장_1주_점수'] + w3*df['ChemVIX_점수']
                df['total'] = total

                for idx in df[df['추세정확도'] < 50].sort_values('total').index[::-1]:
                    score = df.loc[idx].total
                    if len(df[df.total > score])/len(df) > 0.3:
                        break;
                try:
                    threshold_score = df.loc[df[df['추세정확도'] < 50].sort_values('total')[::-1].loc[:idx].index[-2]].total
                except:
                    threshold_score = df.loc[df[df['추세정확도'] < 50].sort_values('total')[::-1].loc[:idx].index[-1]].total

                df['chgrt'] = df.total.diff(1).abs().bfill().values
                for idx in df[(df['추세정확도'] < 50)&(df.total < threshold_score)]['chgrt'].sort_values().index[::-1]:
                    chgrt = df.loc[idx].chgrt
                    if len(df[(df.total >= threshold_score)|(df.chgrt >= chgrt)])/len(df) > 0.3:
                        break;
                chgrt_score = df.loc[idx].chgrt
                
                if chgrt_score < 0.05:
                    tp = len(df[(df['추세정확도'] > 50)&(df.total < threshold_score)]) 
                    fp = len(df[(df['추세정확도'] < 50)&(df.total < threshold_score)]) 
                    tn = len(df[(df['추세정확도'] < 50)&(df.total >= threshold_score)])
                    fn = len(df[(df['추세정확도'] > 50)&(df.total >= threshold_score)])

                else:
                    tp = len(df[(df['추세정확도'] > 50)&(df.total < threshold_score)]) - len(df[(df['추세정확도'] > 50)&(df.total < threshold_score)&(df.chgrt >= chgrt_score)])
                    fp = len(df[(df['추세정확도'] < 50)&(df.total < threshold_score)]) - len(df[(df['추세정확도'] < 50)&(df.total < threshold_score)&(df.chgrt >= chgrt_score)])
                    tn = len(df[(df['추세정확도'] < 50)&(df.total >= threshold_score)]) + len(df[(df['추세정확도'] < 50)&(df.total < threshold_score)&(df.chgrt >= chgrt_score)])
                    fn = len(df[(df['추세정확도'] > 50)&(df.total >= threshold_score)]) + len(df[(df['추세정확도'] > 50)&(df.total < threshold_score)&(df.chgrt >= chgrt_score)])

                #if tn < 10: continue;
                if tp == 0: continue;


                precision = tp/(tp+fn)
                recall = tp/(tp+fp)
                f1 = precision*recall/(precision+recall)

                res_dict[f"{round(w1, 2)}w1_{round(w2, 2)}w2_{round(w3, 2)}w3_{sight}sight"] = recall
                df_dict[f"{round(w1, 2)}w1_{round(w2, 2)}w2_{round(w3, 2)}w3_{sight}sight"] = [df, threshold_score, chgrt_score, (tp+fp)/(tp+fp+tn+fn)]

    maxi = 0
    maxi_key = None
    
    for key in res_dict.keys():
        if res_dict[key] > maxi:
            maxi = res_dict[key]
            maxi_key = key
            
    w1 = float(maxi_key.split('_')[0].split('w1')[0])
    w2 = float(maxi_key.split('_')[1].split('w2')[0])
    w3 = float(maxi_key.split('_')[2].split('w3')[0])
    sight = int(maxi_key.split('_')[3].split('sight')[0])

    df_opt = df_dict[maxi_key][0]
    df_thres = df_dict[maxi_key][1]
    df_chgrt = df_dict[maxi_key][2]
    use_rate = df_dict[maxi_key][3]
    
    df_global['SIGNAL'] =  df_global['SIGNAL'].apply(lambda x: -0.5 if int(x) == 0 else x)
    
    lst = []
    for idx in df_global['SIGNAL'].rolling(sight).mean().index:
        lst.append(1 - (df_global['SIGNAL'].rolling(sight).mean().loc[idx] + 1)/2)

    df_global['시장_4주_점수'] = lst
    df_global['시장_1주_점수'] = df_global['SIGNAL'].apply(lambda x: 0 if int(x) == 1 else 0.5 if x == -0.5 else 1)

    cv_lst = []
    df_global['ChemVIX_점수'] = df_global['CV_TOTAL'].apply(lambda x: float(x)/100)

    #df['추세정확도'] = df['추세정확도'].apply(lambda x: float(x.split('%')[0]))
    df_global = df_global.bfill()

    total = w1*df_global['시장_4주_점수'] + w2*df_global['시장_1주_점수'] + w3*df_global['ChemVIX_점수']
    df_global['total'] = total
    
    total_score = df_global.iloc[-1].total
    chemvix = df_global.iloc[-1]['ChemVIX_점수']
    market_daily = df_global.iloc[-1]['시장_1주_점수']
    market_trend = df_global.iloc[-1]['시장_4주_점수']
    
    if df_chgrt > 0.05:
        if df_global.CV_TOTAL.diff(1).iloc[-1] > df_chgrt:
            chg_sig = True
        else:
            chg_sig = False
    else:
        chg_sig = False
    
    #if df_global.iloc[-1].total > df_thres:
    if df_global.iloc[-1].total > 0.65:
        thres_signal = True
    else:
        thres_signal = False
        
    if chg_sig or thres_signal:
        signal = 1
    else:
        signal = 0
    
    df_global.to_csv(f'{save_path_daily}/df_global.csv')
    df_global.to_csv(f'{save_path_daily_log}/df_global.csv')
    
    
    save_path_daily = save_path + '/' + quarter
    save_path_daily_log = save_path2 + '/' + quarter
    
    if not os.path.exists(save_path_daily):
        os.makedirs(save_path_daily)
    if not os.path.exists(save_path_daily_log):
        os.makedirs(save_path_daily_log)
    
    save_db = pd.DataFrame([f"SCORE{today}", quarter, w1, w2, w3, chemvix, market_daily, market_trend, total_score,
                            df_thres, df_chgrt, use_rate, res_dict[key], sight, signal],
                            index = ['MODEL_ID', 'PRED_DATE', 'WEIGHT1', 'WEIGHT2',
                                    'WEIGHT3', 'CHEMVIX', 'MARKET_DAILY', 'MARKET_TREND',
                                    'TOTAL_SCORE', 'THRESHOLD_SCORE', 'THRESHOLD_DIFF',
                                    'USE_RATE', 'PRECISION', 'TREND_PERIOD', 'USE_YN']).T
    
    save_db.to_csv(f'{save_path_daily}/weight.csv')
    save_db.to_csv(f'{save_path_daily_log}/weight.csv')


empty_date_lst = list(map(lambda x: str(x)[:10], pd.date_range(start='2020-10-07', end=today, freq='W-MON')))

SCORE_PRED_RSLT = dbh.select_data('SCORE_PRED_RSLT', target_db)

if len(SCORE_PRED_RSLT) == 0:
    empty_date_lst = sorted(empty_date_lst)
else:
    empty_date_lst = sorted(set(empty_date_lst).difference(SCORE_PRED_RSLT.PRED_DATE))

print(empty_date_lst)

market_df = dbh.select_data(market_table, dest=target_db)
market_df.SIGNAL = market_df.SIGNAL.apply(lambda x: 1 if x == -1 else 0.5 if x == 0 else 0)


"""
##############################
#    6. 주요 정보 DB 적재    #
##############################
"""

for today in empty_date_lst:
    
    a = ['']+list(map(lambda x: str(x - BDay(0))[:10], pd.date_range(start='2020-10-07', end=today, freq='Q-DEC')))
    b = list(map(lambda x: str(x - BDay(0))[:10], pd.date_range(start='2020-10-07', end=today, freq='Q-DEC')))+['']

    for start_q, end_q in list(zip(a, b)):
        if start_q == '':
            if end_q == '':
                target = '2020-12-31'
            elif today < end_q:
                target = end_q
                break;
        elif end_q != '':
            if (start_q <= today) and (today < end_q):
                target = start_q
                break;
        else:
            target = start_q;

    market4_weight = pd.read_csv(glob(dlp.dataset_paths['AML'] + f'/SCORE/THRSHLD/{target}/weight.csv')[0], index_col=0).WEIGHT1[0]
    market1_weight = pd.read_csv(glob(dlp.dataset_paths['AML'] + f'/SCORE/THRSHLD/{target}/weight.csv')[0], index_col=0).WEIGHT2[0]
    market4_period = pd.read_csv(glob(dlp.dataset_paths['AML'] + f'/SCORE/THRSHLD/{target}/weight.csv')[0], index_col=0).TREND_PERIOD[0]
    chemv_weight = pd.read_csv(glob(dlp.dataset_paths['AML'] + f'/SCORE/THRSHLD/{target}/weight.csv')[0], index_col=0).WEIGHT3[0]
    thres_score = pd.read_csv(glob(dlp.dataset_paths['AML'] + f'/SCORE/THRSHLD/{target}/weight.csv')[0], index_col=0).THRESHOLD_SCORE[0]
    use_rate = pd.read_csv(glob(dlp.dataset_paths['AML'] + f'/SCORE/THRSHLD/{target}/weight.csv')[0], index_col=0).USE_RATE[0]
    precision = pd.read_csv(glob(dlp.dataset_paths['AML'] + f'/SCORE/THRSHLD/{target}/weight.csv')[0], index_col=0).PRECISION[0]

    ChemVIX_res = dbh.select_data(chemvix_table, dest=target_db).drop_duplicates('VIEW_DATE', keep='last').set_index('VIEW_DATE')
    
    a = market_df[market_df.MODEL_ID==sorted(market_df.MODEL_ID.unique())[-1]].set_index('PRED_TARGET_DATE')[['SIGNAL', 'SIGNAL_DESC']]

    CHEM_SCORE = ChemVIX_res.loc[today].TOTAL_SCORE
    MARKET_TREND_SCORE = a.loc[list(map(lambda x: str(x)[:10], pd.date_range(end = today, periods=market4_period, freq='W-MON')))].SIGNAL.mean()
    MARKET_SCORE = a.loc[today].SIGNAL
    TOTAL_SCORE = CHEM_SCORE/100 * chemv_weight + market4_weight * MARKET_TREND_SCORE + market1_weight * MARKET_SCORE
    THRESHOLD_DIFF = 0 if len(dbh.select_data('SCORE_PRED_RSLT', dest=target_db)) == 0 else abs(dbh.select_data('SCORE_PRED_RSLT', dest=target_db).iloc[-1].TOTAL_SCORE - TOTAL_SCORE)

    USE_YN = 1 if ((TOTAL_SCORE > 0.65) or (THRESHOLD_DIFF > 0.2)) else 0 

    df_tmp = pd.DataFrame([f"SCORE{datetime.now().strftime('%Y-%m-%d')}", today, market4_weight, market1_weight, chemv_weight,
                      CHEM_SCORE, MARKET_SCORE, MARKET_TREND_SCORE, TOTAL_SCORE, 
                      thres_score, THRESHOLD_DIFF, use_rate, precision, market4_period, USE_YN],
                    index = ['MODEL_ID', 'PRED_DATE', 'WEIGHT1', 'WEIGHT2', 'WEIGHT3',
                             'CHEMVIX', 'MARKET_DAILY', 'MARKET_TREND', 'TOTAL_SCORE',
                             'THRESHOLD_SCORE', 'THRESHOLD_DIFF', 'USE_RATE', 'PRECISION', 'TREND_PERIOD',' USE_YN']).T
    dbh.save_data(df_tmp, 'SCORE_PRED_RSLT', target_db)
