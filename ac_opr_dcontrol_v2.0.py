# -*- coding: utf-8 -*-
import subprocess
import multiprocessing
import os
from glob import glob
from datetime import datetime
import dlp
import pandas as pd
from pandas.tseries.offsets import BDay 
from dateutil.relativedelta import relativedelta
import argparse
import sys

date = datetime.today().strftime("%Y-%m-%d")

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


## 1: 운영, 0: 개발
if destination == 1:
    dlp.logger.info('운영 배치입니다.')
    prep_path = dlp.dataset_paths['PREP']
    aml_path = dlp.dataset_paths['AML']
    
elif destination == 0:
    dlp.logger.info('개발 배치입니다.')
    prep_path = dlp.dataset_paths['PREP_D']
    aml_path = dlp.dataset_paths['AML_D']
    
else:
    dlp.logger.info('destination 설정 오류입니다.')

    
#################################

path = os.getcwd()

def install(name):
    subprocess.call(['pip', 'install', name])

install('fbprophet')
install('prophet')
install('pygam')
install('convertdate')
install('statsmodels')
install('bayesian-optimization')
install('datatable')
# install('calendar')
# install('korean-lunar-calendar==0.3.1')
# install('LunarCalendar==0.0.9')


########## Preprocess ############
ac_opr_dprep = sorted(glob('./ac_opr_dprep_v*.py'))[-1]

########## ChemVIX ############
ac_opr_chemvix_ABS = sorted(glob('./src/chemvix/ac_opr_dchemvix_ABS*.py'))[-1]

########## Dashboard ############
ac_opr_daily_dbsave = sorted(glob('./src/dashboard/ac_opr_daily_dbsave*.py'))[-1]
ac_opr_daily_summ = sorted(glob('./src/dashboard/ac_opr_ddaily_summary*.py'))[-1]
ac_opr_fxtrading = sorted(glob('./src/dashboard/ac_opr_fxtrading*.py'))[-1]
ac_opr_avg20seq = sorted(glob('./src/dashboard/ac_opr_avg20seq*.py'))[-1]   ## 20개 seq 평균내기 2024.05.22.

########## Drift ############
ac_opr_daily_drift = sorted(glob('./src/drift/drift_analysis*.py'))[-1]
ac_opr_drift_cutoff = sorted(glob('./src/drift/drift_cutoff*.py'))[-1]  #드리프트 함수  변경 

########## Load_data ############
ac_opr_perf_month = sorted(glob('./src/load_data/ac_opr_dmonthperf*.py'))[-1]
ac_opr_perf = sorted(glob('./src/load_data/ac_opr_dperformance*.py'))[-1]
ac_opr_range = sorted(glob('./src/load_data/ac_opr_drange*.py'))[-1]
ac_opr_rank = sorted(glob('./src/load_data/ac_opr_drank*.py'))[-1]
ac_opr_target = sorted(glob('./src/load_data/ac_opr_dtarget*.py'))[-1]

########## Model > operation ############
ac_opr_dprophet = sorted(glob('./src/model/operation/ac_opr_dprophet*.py'))[-1]
ac_opr_dlinear = sorted(glob('./src/model/operation/ac_opr_dlinear_v*.py'))[-1]
ac_opr_densemble = sorted(glob('./src/model/operation/ac_opr_dens*.py'))[-1]
ac_opr_dcombination = sorted(glob('./src/model/operation/ac_opr_dcomb*.py'))[-1]

########## Model > retrain ############
ac_rtrn_prep = sorted(glob('./src/model/retrain/ac_rtrn_prep*.py'))[-1]   # 분기별 중요변수 재선정
ac_rtrn_dpro = sorted(glob('./src/model/retrain/ac_rtrn_dprophet*.py'))[-1]
ac_rtrn_dln_tune = sorted(glob('./src/model/retrain/ac_rtrn_dlinear_tune*.py'))[-1]
ac_rtrn_dln_train = sorted(glob('./src/model/retrain/ac_rtrn_dlinear_train*.py'))[-1]

########## reliability ############
ac_opr_model_reliability = sorted(glob('./src/reliability/ac_opr_model_reliability*.py'))[-1]   ## 보조지표 추가 ## 2024.05.22

########## test ############
fs_info_mgmt = sorted(glob('./src/variable_management/fs_info_mgmt*.py'))[-1]  


# 전처리 진행 여부 결정 FLAG
# 2024-04-09 update: lst에서 BULK_MV_D.csv 제거
lst = ['BULK_BOK_D.csv','BULK_BOK_M.csv','BULK_EIA_D.csv','BULK_FRED_D.csv','BULK_FRED_M.csv',
       'BULK_FRED_Q.csv','BULK_FRED_W.csv','BULK_GDELT_GKG_D.csv','BULK_INFO_D.csv',
       'BULK_INV_BONDS.csv','BULK_INV_CERTIFICATES.csv','BULK_INV_COMMODITIES.csv',
       'BULK_INV_CURRENCIES.csv','BULK_INV_ETFS.csv','BULK_INV_FUNDS.csv',
       'BULK_INV_FXFUTURES.csv','BULK_INV_INDICES.csv','BULK_INV_STOCKS.csv']

prep_flag = 1

for e in lst:
    if len(glob(f"{prep_path}/data/prep/DONE{date}/{e}")) == 0:
        prep_flag = -1
        break;

if len(glob(f"{prep_path}/data/prep/DONE{date}/df_imp_ti_v{date}.csv")) == 0:
    prep_flag = -1
if len(glob(f"{prep_path}/data/prep/DONE{date}/df_input_M+1_v{date}.csv")) == 0:
    prep_flag = -1
if len(glob(f"{prep_path}/data/prep/DONE{date}/df_input_M+4_v{date}.csv")) == 0:
    prep_flag = -1


## 분기 및 금요일 세팅
year = date.split('-')[0]
rtrn_date_lst = []

## 항상 밑에서 세번째 금요일을 가져오도록 2024.02.19 반영    
for first_date in [f"{year}-03-01", f"{year}-06-01", f"{year}-09-01", f"{year}-12-01"]:
    first_date = pd.to_datetime(first_date)
    last_date =  first_date + relativedelta(months = 1)-BDay(1)
    friday_list = sorted(x for x in pd.date_range(first_date, last_date).tolist() if x.weekday() == 4)
    rtrn_date_lst.append(friday_list[-3].strftime('%Y-%m-%d'))


import time
start = time.time()

try:
    ######################################################################
    #                                                                    #
    #                              일별 배치                              #
    #                                                                    #
    ######################################################################

    if prep_flag == -1:
        print('{} : DAILY PREP ERROR PLZ Check and retry dcontrol'.format(date))
        dlp.logger.info('{} : DAILY PREP ERROR PLZ Check and retry dcontrol'.format(date))

    else: # 전처리가 없으면 종료되도록
        
        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_target), date, str(destination)])
        target_end_time = time.time()
        dlp.logger.info('TARGET 소요시간 :{}'.format(target_end_time - start))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_dprophet), date, str(destination)])
        pro_end_time = time.time()
        dlp.logger.info('DPRO 소요시간 :{}'.format(pro_end_time - target_end_time ))

        SAVE_ROOT_MODEL_RTRN = os.path.join(aml_path, '{}'.format('rtrn'))
        status_flag = pd.read_csv(SAVE_ROOT_MODEL_RTRN+'/status_flag.csv', index_col=0)

        time_status = 0

        while True:
            time.sleep(60)
            time_status += 60
            ## 24.01.15 수정ㄴ
            ## flag == 1이면 이어서 돌게끔
            status_flag = pd.read_csv(SAVE_ROOT_MODEL_RTRN+'/status_flag.csv', index_col=0)
            if status_flag.iloc[0].STATUS_FLAG == 1:
                dlp.logger.info("소요시간: {}".format(time_status))
                break;
            elif time_status % 600:
                dlp.logger.info("Not yet {}".format(time_status))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_dlinear), date, str(destination)])
        dln_end_time = time.time()
        dlp.logger.info('DLN 소요시간 :{}'.format(dln_end_time - pro_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_densemble), date, str(destination)])
        ens_end_time = time.time()
        dlp.logger.info('DENS 소요시간 :{}'.format(ens_end_time - dln_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_dcombination), date, str(destination)])
        cmb_end_time = time.time()
        dlp.logger.info('DCMB 소요시간 :{}'.format(cmb_end_time - ens_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_rank), date, str(destination)])
        rank_end_time = time.time()
        dlp.logger.info('RANK 소요시간 :{}'.format(rank_end_time - cmb_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_perf), date, str(destination)])
        perf_end_time = time.time()
        dlp.logger.info('일별 성능 산출 소요시간 :{}'.format(perf_end_time - rank_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_perf_month), date, str(destination)])
        perf_month_end_time = time.time()
        dlp.logger.info('월별 성능 산출 소요시간 :{}'.format(perf_month_end_time - perf_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_range), date, str(destination)])
        range_end_time = time.time()
        dlp.logger.info('RANGE 소요시간 :{}'.format(range_end_time - perf_month_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_daily_summ), date, str(destination)])
        summ_end_time = time.time()
        dlp.logger.info('DAILY_SUMM 소요시간 :{}'.format(summ_end_time - range_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_daily_dbsave), date, str(destination)])
        db_save_end_time = time.time()
        dlp.logger.info('대시보드 DB 적재 소요시간 :{}'.format(db_save_end_time - summ_end_time))

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_fxtrading), date, str(destination)])
        fxtrading_end_time = time.time()
        dlp.logger.info('FX_Trading DB 적재 소요시간 :{}'.format(fxtrading_end_time - db_save_end_time))           

        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_chemvix_ABS), date, str(destination)])
        cv_end_time = time.time()
        dlp.logger.info('CV 소요시간 :{}'.format(cv_end_time - fxtrading_end_time))
        
        #### 20개 seq 평균 #### 2024.05.22
        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_avg20seq), date, str(destination)])
        avg20seq_end_time = time.time()
        dlp.logger.info('20개 sequence 평균 적재 소요시간 :{}'.format(avg20seq_end_time - cv_end_time))        
        
        #### 드리프트 산출 #### 2024.08.09
        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_daily_drift), date, str(destination)])
        daily_drift_end_time = time.time()
        dlp.logger.info('Dirft 소요시간 :{}'.format(daily_drift_end_time - avg20seq_end_time))

        #### 보조지표 #### 2024.05.22
        subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_model_reliability), date, str(destination)])
        reliability_end_time = time.time()
        dlp.logger.info('보조지표 소요시간 :{}'.format(reliability_end_time - daily_drift_end_time))
        

        ######################################################################
        #                                                                    #
        #                             재학습 배치                             #
        #                                                                    #
        ######################################################################

        if datetime.strptime(date, '%Y-%m-%d').weekday() == 4:


            ################# 분기별 중요변수 재선정 + 파라미터 재학습 #############################################

            if date in rtrn_date_lst:

                Q_rtrn_time = time.time()                
                subprocess.check_output(['python3', '{}/{}'.format(path, ac_rtrn_prep), date, str(destination)])
                prep_rtrn_end_time = time.time()
                dlp.logger.info('PREP RTRN 소요시간 :{}'.format(prep_rtrn_end_time - Q_rtrn_time))

                subprocess.check_output(['python3', '{}/{}'.format(path, ac_rtrn_dpro), date, str(destination)])
                dpro_rtrn_end_time = time.time()
                dlp.logger.info('PROPHET 파라미터 재선정 소요시간 :{}'.format(dpro_rtrn_end_time - prep_rtrn_end_time))

                dlp.logger.info('원래 파라미터 재선정 시작!!!!!!!!')
                subprocess.check_output(['python3', '{}/{}'.format(path, ac_rtrn_dln_tune), date, str(destination)])
                dln_rtrn_end_time = time.time()
                dlp.logger.info('DLinear 파라미터 재선정 소요시간 :{}'.format(dln_rtrn_end_time - dpro_rtrn_end_time))
                dlp.logger.info('원래 파라미터 재선정 완료!!!!!!!!')

                ###변수관리 관련####  2024.05.22
                dlp.logger.info('변수관리 fs 업데이트 시작!!!!!!!!')
                subprocess.check_output(['python3', '{}/{}'.format(path, fs_info_mgmt), date, str(destination)])
                test_fs_info_mgmt_time = time.time()
                dlp.logger.info('변수관리 fs 업데이트 :{}'.format(test_fs_info_mgmt_time - dln_rtrn_end_time))

                ###드리프트 컷오프 산출 ####  2024.08.09 (주석 제거)
                subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_drift_cutoff), date, str(destination)])
                test_fs_info_mgmt = time.time()
                dlp.logger.info('연 1회 드리프트 cutoff 재선정')                

            ################################ 금요일: DLinear 재학습 ##########################################

            rtrn_time = time.time()
            dlp.logger.info('DLinear 재학습 이전 전처리 시작!')
            subprocess.check_output(['python3', '{}/{}'.format(path, ac_opr_dprep),date,str(destination),'Retrain'])
            preproces_end_time = time.time()
            dlp.logger.info('DLinear 재학습 이전 전처리 소요시간 :{}'.format(preproces_end_time - rtrn_time))
            dlp.logger.info('DLinear 재학습 이전 전처리 완료!')
            
            dlp.logger.info('DLinear 재학습 시작!')
            subprocess.check_output(['python3', '{}/{}'.format(path, ac_rtrn_dln_train), date, str(destination)])
            train_end_time = time.time()
            dlp.logger.info('DLinear 학습 소요시간 :{}'.format(train_end_time - preproces_end_time))
            dlp.logger.info('DLinear 재학습 완료!')
            
except subprocess.CalledProcessError as e:
    raise RuntimeError("command '{}' \n return with error (code {}): \n{}".format(e.cmd, e.returncode, e.output))
