# -*- coding: utf-8 -*-
# # 읽는건 직접 쿼리, 쓰는건 dbh로 

# import sqlite3
# from sqlite3 import Error
from glob import glob
import pandas as pd
import sys
from datetime import datetime,timedelta
import os
import dlp
from glob import glob
import numpy as np


sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh


from pypika import Query, Table, Field,MySQLQuery

"""
2024-06-03 수정본, 
1. ManageFSResults 에서 get_p2ranksum 함수 실행 시 mldl 데이터셋에서 csv 파일로 읽어오는걸 최초 변수선정 데이터셋 적재 시 snowflake db에 같이 적재하도록 함

-------------------------------------

2024-06-14 수정본,
1. ManageFSRequests 에서 get_fs_date 함수 실행 시 mldl 데이터셋에서 csv 파일로 읽어오는걸 tb_chvs_var_management_fx_model_fs_info 테이블에서 쿼리하도록 함

get_fs_date 수정 전:

def get_fs_date(self,today):
    select_date = prep.get_fs_ver(self.path_FS, today)
    return select_date
--> prep.get_fs_ver 가 mldl 상의 csv 파일을 참조함

get_fs_date 수정 후:
def get_fs_date(self,today):
    get_current_fs_cmd=Query.from_(self.fs_info).select('FS_DATE').distinct()
    get_current_fs_list=self.run_sql_cmd(get_current_fs_cmd,cmd_type='read')['FS_DATE'].to_list()
    avail_fs_list=sorted([i for i in get_current_fs_list if i <= today])
    return avail_fs_list[-1]

-------------------------------------

2024-07-03 수정본,
1. ManageFSRequests > get_updated_fs 실행 시 rq_info_whole=mfsr.read_rq_info() 를 rq_info_whole=self.select_rq 로 변경
    --> mfsr.read_rq_info() 로 할 시, 모든 rq_info 테이블을 쿼리해 과거 항목까지 Join되는 것을 확인


get_updated_fs 수정 전:

def get_updated_fs(self):
    prev_fri=self.get_prev_week_friday(input_date=self.query_date)+timedelta(hours=23)
    mfsr=ManageFSResults(m_what=self.m_what,query_time=prev_fri,var_meta=self.var_meta)
    
    week_before_drop_list=mfsr.get_drop_vars()
    week_before_add_list=mfsr.get_new_vars()['VAR_NAME'].values
    fs_default_vars=self.get_default_fs()
    fs_default_vars['USED']=np.where(fs_default_vars['VAR_NAME'].isin(week_before_drop_list),0,fs_default_vars['USED'])
    #print(week_before_add_list)
    fs_default_vars['USED']=np.where(fs_default_vars['VAR_NAME'].isin(week_before_add_list),1,fs_default_vars['USED'])
    
    rq_info_whole=mfsr.read_rq_info()
    rq_info_whole=rq_info_whole.rename(columns={'ACTION':'USED'})
    rq_info_replace_dict={row['VAR_NAME']:row['USED'] for idx, row in rq_info_whole.iterrows()}
    
    final_df=fs_default_vars[fs_default_vars['USED']==1].drop('USED',axis=1).merge(rq_info_whole[['VAR_NAME','USED','FS_DATE']],how='left',left_on='VAR_NAME',right_on='VAR_NAME').fillna(1)
    final_df['STATUS']=np.where((final_df['USED']=='0')|(final_df['USED']=='-1')|(final_df['USED']==-1)|(final_df['USED']==0),'제거','사용')
    #return fs_default_vars,week_before_add_list
    return final_df

get_updated_fs 수정 후:

def get_updated_fs(self):
    prev_fri=self.get_prev_week_friday(input_date=self.query_date)+timedelta(hours=23)
    mfsr=ManageFSResults(m_what=self.m_what,query_time=prev_fri,var_meta=self.var_meta)
    
    week_before_drop_list=mfsr.get_drop_vars()
    week_before_add_list=mfsr.get_new_vars()['VAR_NAME'].values
    fs_default_vars=self.get_default_fs()
    fs_default_vars['USED']=np.where(fs_default_vars['VAR_NAME'].isin(week_before_drop_list),0,fs_default_vars['USED'])
    #print(week_before_add_list)
    fs_default_vars['USED']=np.where(fs_default_vars['VAR_NAME'].isin(week_before_add_list),1,fs_default_vars['USED'])
    
    rq_info_whole=self.select_rq ########## 20240703 업데이트 ##########
    rq_info_whole=rq_info_whole.rename(columns={'ACTION':'USED'})
    rq_info_replace_dict={row['VAR_NAME']:row['USED'] for idx, row in rq_info_whole.iterrows()}
    
    final_df=fs_default_vars[fs_default_vars['USED']==1].drop('USED',axis=1).merge(rq_info_whole[['VAR_NAME','USED','FS_DATE']],how='left',left_on='VAR_NAME',right_on='VAR_NAME').fillna(1)
    final_df['STATUS']=np.where((final_df['USED']=='0')|(final_df['USED']=='-1')|(final_df['USED']==-1)|(final_df['USED']==0),'제거','사용')
    #return fs_default_vars,week_before_add_list
    return final_df
"""





class ConnectDB():
    
    def __init__(self):
        cwd_ls=os.listdir(os.getcwd())
        self.fs_info='tb_chvs_var_management_fx_model_fs_info'
        self.rq_info='tb_chvs_var_management_fx_model_request_info'
        self.dest=1 ##운영계로 연결
        self.snowflake_con=dbh.snowflake_conn(dest=self.dest)
        self.snowflake_cursor = self.snowflake_con.cursor()
        
    def run_sql_cmd(self,sql_cmd,cmd_type):
        '''
        Input:
        sql_cmd: str , SQL 코드로 되어 있는 string
        cmd_type: SQL 코드 실행 종류
        
        Output:
        1. cmd_type == 'READ' 인 경우 DataFrame
        2. cmd_type =='MODIFY' 인 경우 None (변경사항만 적용)
        
        Process:
        -
        '''
        
        if cmd_type.upper()=='READ':
            self.snowflake_cursor.execute(str(sql_cmd).replace("\"",""))
            columns = [col[0] for col in self.snowflake_cursor.description]
            snowflake_df = pd.DataFrame(self.snowflake_cursor.fetchall(), columns=columns)
            return snowflake_df
        
        elif cmd_type.upper()=='MODIFY':
            self.snowflake_cursor.execute(str(sql_cmd).replace("\"",""))
            return None
        else:
            print('Only read or write supported')
            
            return None
        
    def read_sql(self,table):
        '''
        Input:
        읽어올 테이블 명(string)
        
        Output:
        읽어온 테이블 결과 DataFrame
        
        Process:
        1. 테이블 명 적용해 Query 생성
        2. Query 적용
        '''
        read_query=Query.from_(table).select('*')
        result=self.run_sql_cmd(read_query,cmd_type='read')
        
        return result
    
    def truncate_sql(self,table):
        '''
        Input:
        내용을 삭제할 테이블 명(string)
        
        Output:
        None
        
        Process:
        1. 테이블 명 적용해 Query 생성
        2. Query 적용
        '''
        truncate_query = f"truncate table {table}"
        self.run_sql_cmd(truncate_query,cmd_type='modify')
        return None
    
    def write_sql(self,df,table,if_exists):
        '''
        Input:
        1. df : 삽입(대체)할 DataFrame
        2. table : 적용할 table 명
        3. if_exists: table 내 내용이 있을 경우 선택 (추가할지 혹은 대체할지)
        
        Output:
        None
        
        Process:
        1. 삽입할 DataFrame 전처리 및 SQL 코드 생성
        2. if_exists와 table에 따라 적용
        '''
        
        rows=[tuple(row) for row in df.to_numpy()]
        insert_query=Query.into(table).insert(*rows)
        
        if if_exists=='append':
            self.run_sql_cmd(insert_query,cmd_type='modify')
        elif if_exists=='replace':
            self.truncate_sql(table)
            self.run_sql_cmd(insert_query,cmd_type='modify')
        else:
            print('check if_exists')
        return None
    
    def close_con(self):
        '''
        Input:
        없음
        
        Output:
        None
        
        Process:
        1. 커넥션 종료
        '''
        
        self.con.close()
        return None

class UpdateFSInfo(ConnectDB):
    
    
    def __init__(self):
        super().__init__()
        self.fs_info='tb_chvs_var_management_fx_model_fs_info'
        self.rq_info='tb_chvs_var_management_fx_model_request_info'
        #self.dest=self_dest
        
        self.fs_dir=dlp.dataset_paths['PREP'] +'/data/fs'
        self.fill_fs_info()
        
    def check_current_fs_ls(self):
        '''
        Input:
        없음
        
        Output:
        현재 tb_chvs_var_management_fx_model_fs_info 테이블에서 사용가능한 fs 정보가 포함된 list
        
        Process:
        -
        '''
        
        get_current_fs_cmd=Query.from_(self.fs_info).select('FS_DATE').distinct()
        get_current_fs_list=self.run_sql_cmd(get_current_fs_cmd,cmd_type='read')['FS_DATE'].to_list()
        return sorted(list(get_current_fs_list))
        
    def check_available_fs_ls(self):
        
        '''
        Input:
        없음
        
        Output:
        현재 데이터셋에서 사용가능한 fs 정보가 포함된 list
        
        Process:
        -
        '''
        FS_folder_list=os.listdir(self.fs_dir)
        return sorted(list(FS_folder_list))
    
    def check_missing_fs_ls(self):
        '''
        Input:
        없음
        
        Output:
        현재 데이터셋에서 사용가능하나 tb_chvs_var_management_fx_model_fs_info에 없는 fs 정보 탐색
        
        Process:
        -
        '''
        current_fs=self.check_current_fs_ls()
        available_fs=self.check_available_fs_ls()
        
        return [c for c in available_fs if (c.replace('FS','') not in current_fs) & ( c != 'FS-f')]
    
    def get_fs_info(self,fs_ver,m_what):
        
        '''
        Input:
        fs_ver : fs 일자 (예: 2024-09-13)
        m_what : 예측 모델 종류 (예: M+1)
        
        Output:
        M_WhAT,FS_DATE,VAR_NAME,USED,P2RANKSUM,UPDATE_DATE가 포함된 DataFrame
        
        Process:
        1. fs 정보가 저장된 path에서 pearson_result dataframe을 load
        2. ac_preprocess_util 에서 get_feat을 활용해 주요변수 추출 -->(1)
        3. ac_preprocess_util 에서 get_feat을 활용해 주요변수 추출 2배수를 추출 --> (2)
        4. 주요변수 2배수의 p2Ranksum 정보 추출
        5. 주요변수 2배수 DataFrame 중에서 (1) 에 포함된 변수는 USED를 1로 지정
        6. 위 정보가 적용된 DataFrame 생성
        
        '''
        
        if m_what=='M+1':
            m_dates=20
            v_num=70
        elif m_what=='M+4':
            m_dates=80
            v_num=30
        else:
            print('Check model info')
            return 'Check model info'
        
        date_fs_directory=os.path.join(self.fs_dir,fs_ver)
        path_fs_m=sorted(glob(os.path.join(date_fs_directory,f'{str(m_dates)}_pearson_result_2*.csv')))[0]
        
        df_fs_rslt_m = pd.read_csv(path_fs_m, index_col = 0, encoding = 'cp949')
        _, df_feat_imp_m = prep.get_feat(None, df_fs_rslt_m, self.var_meta, v_num)
        _, df_feat_imp_m_double = prep.get_feat(None, df_fs_rslt_m, self.var_meta, v_num*2)

        df_feat_m_double_list=list(df_feat_imp_m_double['Field'].unique())

        df_feat_m_list=list(df_feat_imp_m['Field'].unique())
        df_feat_m_double_list_in_model=[1 if i in df_feat_m_list else 0 for i in df_feat_m_double_list ]
        
        
        df_feat_m_double_list_p2ranksum=[df_fs_rslt_m[df_fs_rslt_m['col']==c]['p2Ranksum'].values[0].astype(int) for c in df_feat_m_double_list]
        
        
        df=pd.DataFrame({'M_WHAT':m_what,'FS_DATE':fs_ver.split('FS')[1],'VAR_NAME':df_feat_m_double_list,'USED':df_feat_m_double_list_in_model,'P2RANKSUM':df_feat_m_double_list_p2ranksum,'UPDATE_DATE':str(datetime.now())})
        
        return df
    
    def get_fs_info_both_mwhat(self,fs_ver):
        
        '''
        Input:
        fs_ver : fs 일자 (예: 2024-09-13)
        
        Output:
        M+1 , M+4의 정보가 포함된 DataFrame
        
        Process:
        -
        
        '''
        dfm1=self.get_fs_info(fs_ver,m_what='M+1')
        dfm4=self.get_fs_info(fs_ver,m_what='M+4')
        return pd.concat([dfm1,dfm4])
    
    def fill_fs_info(self):
        '''
        Input:
        없음
        
        Output:
        None
        
        Process:
        1. 데이터셋 상의 FS와 tb_chvs_var_management_fx_model_fs_info에 상의 FS를 비교해 없는 FS의 정보를 tb_chvs_var_management_fx_model_fs_info에 추가함
        
        '''
        missing_fs=self.check_missing_fs_ls()
        
        
        
        if len(missing_fs) !=0:
            self.var_meta=dbh.select_data('VAR_META', 1)
            for fs in missing_fs:
                df=self.get_fs_info_both_mwhat(fs)
                self.write_sql(df,self.fs_info,'append')
        else:
            pass
        
        return None
    
    def read_fs_info(self):
        '''
        Input:
        없음
        
        Output:
        None
        
        Process:
        1. 데이터셋 상의 FS와 tb_chvs_var_management_fx_model_fs_info에 상의 FS를 비교해 없는 FS의 정보를 tb_chvs_var_management_fx_model_fs_info에 추가함        
        
        '''
        if read_fs_info_cmd==None:
            read_fs_info_cmd=Query.from_(self.fs_info).select('*')
        else:
            pass
        df=self.read_sql(read_fs_info_cmd)
        return df

class ManageFSRequests(ConnectDB):
    
    def __init__(self,m_what):
        
        super().__init__()
        self.m_what=m_what
#         self.path_PREP = dlp.dataset_paths['PREP'] +'/data/'
#         self.path_FS = self.path_PREP+'fs/'
        #self.dest=self_dest
        
    def get_fs_date(self,today):
        '''
        Input:
        없음
        
        Output:
        활용가능한 가장 최신 FS 정보 string
        
        Process:
        1. tb_chvs_var_management_fx_model_fs_info에 있는 가장 마지막 fs를 가져옴
        
        '''
        get_current_fs_cmd=Query.from_(self.fs_info).select('FS_DATE').distinct()
        get_current_fs_list=self.run_sql_cmd(get_current_fs_cmd,cmd_type='read')['FS_DATE'].to_list()
        avail_fs_list=sorted([i for i in get_current_fs_list if i <= today])
        return avail_fs_list[-1]
        
    def read_rq_info(self):
        
        '''
        Input:
        없음
        
        Output:
        tb_chvs_var_management_fx_model_request_info 테이블을 읽어옴
        
        Process:
        -
        '''
        
        read_rq_db_cmd=Query.from_(self.rq_info).select('*')
        request_db=self.read_sql(read_rq_db_cmd)
        return request_db
    
    def apply_request(self,var_name,action,request_time=datetime.now()):
        
        '''
        Input:
        없음
        
        Output:
        None
        
        Process:
        1. 가장 최근 FS 정보를 가져옴
        2. 변수 변경 Request를 양식에 맞게 조정 --> tmp_df
        3. 해당 변수가 같은 FS 내에 있는 지 확인
        4_a. 같은 FS 내에 없을 경우, cmd_type를 append로 적용
        4_b. 같은 FS 내에 있을 경우, cmd_type를 modify로 적용
        '''
        
        fs_date=self.get_fs_date(str(request_time.date()))
        tmp_df=pd.DataFrame({'M_WHAT':self.m_what,'VAR_NAME':var_name,'ACTION':action,'REQUEST_TIME':str(request_time), 'FS_DATE':fs_date , 'UPDATE_DATE':request_time},index=[0])
        
        #Check if var_name exists in the request_db
        table=Table(self.rq_info)
        check_query=Query.from_(self.rq_info).select('VAR_NAME').where(table.M_WHAT==self.m_what).where(table.VAR_NAME==var_name).where(table.FS_DATE==fs_date)
        
        if self.run_sql_cmd(check_query,cmd_type='read').empty:
            self.write_sql(tmp_df,self.rq_info,'append')
        else:
            table=Table(self.rq_info)
            modify_query=Query.update(table).set(table.ACTION,action).where(table.M_WHAT==self.m_what).where(table.VAR_NAME==var_name).where(table.FS_DATE==fs_date)
            self.run_sql_cmd(modify_query,cmd_type='modify')
        
        return None


class ManageFSResults(ManageFSRequests):
    
    def __init__(self,query_time,m_what,var_meta='None'):
        super().__init__(m_what)
        self.m_what=m_what
        self.query_time=query_time
        self.query_date=query_time.date()
        self.query_year=query_time.year
        self.query_week=query_time.isocalendar()[1]
        self.select_date=self.get_fs_date(str(self.query_date))
        self.select_rq=self.get_query_time_rq_info()
        if type(var_meta)==str:
            var_meta_query=Query.from_('tb_chvs_l0_pu_ac_var_meta_m').select('*')
            self.var_meta=self.run_sql_cmd(var_meta_query,cmd_type='read')
            
            #dbh.select_data('VAR_META', 1)
        else:
            self.var_meta=var_meta

#     def get_prev_week_friday_old(self,input_date):
#         days_until_friday=(input_date.weekday()-4)%7
#         previous_friday=input_date - timedelta(days=days_until_friday)
#         return pd.to_datetime(previous_friday)

    def get_prev_week_friday(self,input_date):
        '''
        직전 금요일을 구하는 함수
        '''
        input_weekday=input_date.weekday()
        days_to_subtract=(input_weekday+3)%7
        last_friday=input_date - timedelta(days=days_to_subtract)
        if last_friday==input_date:
            last_friday -= timedelta(days=7)
        return pd.to_datetime(last_friday)
        
    def get_p2ranksum(self):
        '''
        실행 일자 기준에 맞는 tb_chvs_var_management_fx_model_fs_info에서 VAR_NAME과 P2RANKSUM을 쿼리하는 함수
        '''
        table=Table(self.fs_info)
        get_default_fs_cmd=Query.from_(self.fs_info).select('*').where(table.FS_DATE==self.select_date).where(table.M_WHAT==self.m_what)
        
        return get_default_fs_cmd[['VAR_NAME','P2RANKSUM']]
    
    def get_var_meta_essential(self):
        '''
        VAR_META 상 변수가 금융팀 Essential 변수 여부를 쿼리하는 함수
        
        '''
        return self.var_meta[['VAR_NAME','ESSENTIAL']].rename(columns={'VAR_NAME':'VAR_NAME_ORG'})
    
    def get_default_fs(self):
        '''
        초기 변수 재선정 상태를 반환하는 함수 --> tb_chvs_var_management_fx_model_fs_info에 저장되어 있는 상태 그대로
        '''
        table=Table(self.fs_info)
        get_default_fs_cmd=Query.from_(self.fs_info).select('*').where(table.FS_DATE==self.select_date).where(table.M_WHAT==self.m_what)
        fs_select_info=self.run_sql_cmd(get_default_fs_cmd,cmd_type='read')
        
        return fs_select_info
    
    def get_add_info_default_fs(self):
        """
        초기 변수 재선정 상태를 반환하는 함수에 금융팀 essential 여부를 포함시키는 함수
        """
        fs_default_vars=self.get_default_fs()
        var_essential=self.get_var_meta_essential()
        
        fs_default_vars_rank=fs_default_vars.copy()
        fs_default_vars_rank['VAR_NAME_ORG']=[prep.get_org_var_name(c) for c in fs_default_vars_rank['VAR_NAME']]
        fs_default_vars_rank_ess=fs_default_vars_rank.merge(var_essential,how='left',left_on='VAR_NAME_ORG',right_on='VAR_NAME_ORG').drop('VAR_NAME_ORG',axis=1)
        
        return fs_default_vars_rank_ess
    
    def get_query_time_rq_info(self):
        '''
        실행된 시간에 따라 현재 FS기준에 적재된 Request 모음을 쿼리하는 함수
        '''
        
        table=Table(self.rq_info)
        query_time_rq_cmd=Query.from_(self.rq_info).select('*').where(table.FS_DATE==self.select_date).where(table.M_WHAT==self.m_what)
        select_rq=self.run_sql_cmd(query_time_rq_cmd,cmd_type='read')
        
        return select_rq
    
    def get_drop_vars(self,accumulate=True):
        '''
        Input:
        accumulate : bool , 현재 주차와 관계 없이 모든 Request 내에서 변수 제거 이력이 필요한 경우
        
        Output:
        실행 일자 기준 주차에 제거가 요청된 변수로 구성된 list
        
        Process:
        1. tb_chvs_var_management_fx_model_request_info 에 제거가 요청된 변수 추출 및 실행 일자 기준 미만으로 필터링
        2_a. accumulate가 True 인경우 : 함수 실행 기준 년 / 주차와 관계 없이 FS에 맞는 실행 일자 이전 모든 제거 리퀘스트 추출
        2_b. accumulate가 False 인 경우 : 함수 실행 기준 년/주차가 일치하는 모든 제거 리퀘스트 추출
        
        '''
        select_rq=self.select_rq
        select_rq=select_rq[select_rq['ACTION'].astype(int)==-1]
        select_rq['REQUEST_TIME']=pd.to_datetime(select_rq['REQUEST_TIME'])
        select_rq=select_rq[select_rq['REQUEST_TIME']<=self.query_time]
        
        if accumulate:
            return list(select_rq['VAR_NAME'].unique())
        else:
            
            select_rq['YEAR']=[i.year for i in select_rq['REQUEST_TIME']]
            select_rq['WEEK_NO']=[i.isocalendar()[1] for i in select_rq['REQUEST_TIME']]
            
            select_rq=select_rq[(select_rq['YEAR']==self.query_year) & (select_rq['WEEK_NO']==self.query_week)]
            return list(select_rq['VAR_NAME'].unique())
    
    def get_new_vars(self):
        '''
        Input:
        
        Output:
        새롭게 추가할 변수 정보가 포함된 DataFrame
        
        Process:
        1. 해당 FS에 맞는 변수가 포함된 DataFrame 호출
        2. 실행 일자에 맞는 변수 제거 리퀘스트 List 산출
        3. FS (중요변수 2배수가 저장되어 있음)에서 아래 요건에 맞게 후순위 변수 산출
        3_a. Essential 변수의 경우, Essential 에서 P2RANKSUM 기준 후순위
        3_b. Essential 변수가 아닌 경우, NON - Essential 에서 P2RANKSUM 기준 후순위
        4. 새롭게 추가할 변수 정보가 포함된 DataFrame 생성 --> new_add_df
        
        
        '''
        
        default_add_info=self.get_add_info_default_fs()
        drop_list=self.get_drop_vars(accumulate=True)
        
        essential_counts=default_add_info[default_add_info['VAR_NAME'].isin(drop_list)]['ESSENTIAL'].value_counts()
        default_add_info['USED']=np.where(default_add_info['VAR_NAME'].isin(drop_list),-1,default_add_info['USED'])
        
        non_used_vars_essential=default_add_info[(default_add_info['USED']==0)&(default_add_info['ESSENTIAL']==1)].sort_values('P2RANKSUM')
        non_used_vars_non_essential=default_add_info[(default_add_info['USED']==0)&(default_add_info['ESSENTIAL']==0)].sort_values('P2RANKSUM')

        if 1 in essential_counts.index:
            newly_added_essential=non_used_vars_essential['VAR_NAME'].iloc[:essential_counts.loc[1]].to_list()
            essential_new_add_df=pd.DataFrame({'VAR_NAME':newly_added_essential,'ESSENTIAL':1},index=[0 for i in newly_added_essential])
        else:
            essential_new_add_df=pd.DataFrame()

        if 0 in essential_counts.index:
            newly_added_non_essential=non_used_vars_non_essential['VAR_NAME'].iloc[:essential_counts.loc[0]].to_list()
            non_essential_new_add_df=pd.DataFrame({'VAR_NAME':newly_added_non_essential,'ESSENTIAL':0},index=[0 for i in newly_added_non_essential])
        else:
            non_essential_new_add_df=pd.DataFrame()

        new_add_df=pd.concat([essential_new_add_df,non_essential_new_add_df])
        
        base_df=pd.DataFrame(columns=['VAR_NAME','ESSENTIAL'])
        
        if new_add_df.empty:
            new_add_df= base_df
        
        return new_add_df
    
    def week_before_get_new_vars(self):
        '''
        이전 금요일 기준으로 ManageFSResults 인스턴스 생성 후 get_new_vars() 실행 
        '''
        
        prev_fri=self.get_prev_week_friday(input_date=self.query_date)+timedelta(hours=23)
        mfsr=ManageFSResults(m_what=self.m_what,query_time=prev_fri,var_meta=self.var_meta)
        return mfsr.get_new_vars()
    
    def get_newly_added_vars(self):
        '''
        Input:
        None
        
        Output:
        이번주에 새롭게 추가된 변수 정보가 포함된 DataFrame
        
        Process:
        1. 이전 금요일 기준으로 ManageFSResults 인스턴스 생성 후 get_new_vars() 실행  -- (1)
        2. 금주 기준으로 ManageFSResults 인스턴스 생성 후 get_new_vars() 실행  -- (2)
        3. (2)에서 (1)에 포함되지 않은 변수 추출 후 VAR_META 상의 VAR_DESC 정보를 포함하여 반환
        '''
        
        base_df=pd.DataFrame(columns=['VAR_NAME','ESSENTIAL'])
        current_week=self.get_new_vars()
        past_week=self.week_before_get_new_vars()

#         print(current_week)
#         print(past_week)

        if past_week.empty:
            past_week=base_df
        else:
            pass
        
        if current_week.empty:
            current_week=base_df
        else:
            pass
        
        current_week_new=current_week[~current_week['VAR_NAME'].isin(past_week['VAR_NAME'].values)]
        current_week_new['org_var']=[prep.get_org_var_name(c) for c in current_week_new['VAR_NAME']]
        current_week_new=current_week_new.merge(self.var_meta[['VAR_NAME','VAR_DESC']].rename(columns={'VAR_NAME':'VAR_NAME_META'}),how='left',left_on='org_var',right_on='VAR_NAME_META')
        current_week_new=current_week_new[['VAR_NAME','VAR_DESC']]
        return current_week_new
    
    def get_newly_added_vars_prev_week(self):
        
        '''
        Input:
        None
        
        Output:
        이번주에 새롭게 추가된 변수 정보가 포함된 DataFrame
        
        Process:
        1. 이전 금요일 기준으로 ManageFSResults 인스턴스 생성 후 get_new_vars() 실행  -- (1)
        2. 금주 기준으로 ManageFSResults 인스턴스 생성 후 get_new_vars() 실행  -- (2)
        3. (2)에서 (1)에 포함되지 않은 변수 추출 후 VAR_META 상의 VAR_DESC 정보를 포함하여 반환
        
        ** 실제로 쓰이는지 확인 필요
        '''
        
        base_df=pd.DataFrame(columns=['VAR_NAME','ESSENTIAL'])
        prev_fri=self.get_prev_week_friday(input_date=self.query_date)+timedelta(hours=23)
        mfsr=ManageFSResults(m_what=self.m_what,query_time=prev_fri,var_meta=self.var_meta)
        current_week=mfsr.get_new_vars()
        past_week=mfsr.week_before_get_new_vars()
        
        if past_week.empty:
            past_week=base_df
        else:
            pass
        
        if current_week.empty:
            current_week=base_df
        else:
            pass
        
        current_week_new=current_week[~current_week['VAR_NAME'].isin(past_week['VAR_NAME'].values)]
        current_week_new['org_var']=[prep.get_org_var_name(c) for c in current_week_new['VAR_NAME']]
        current_week_new=current_week_new.merge(self.var_meta[['VAR_NAME','VAR_DESC']].rename(columns={'VAR_NAME':'VAR_NAME_META'}),how='left',left_on='org_var',right_on='VAR_NAME_META')
        current_week_new=current_week_new[['VAR_NAME','VAR_DESC']]
        
        return current_week_new
    
    def get_updated_fs(self):
        '''
        Input:
        없음
        
        Output:
        저번주 금요일까지의 Request가 적용 및 화면에 맞게 format된 DataFrame
        
        Process:
        1. 저번주 금요일자로 ManageFSResults 인스턴스 생성
        2. 저번주 금요일자의 drop list와 add list 산출
        3. 리퀘스트 내용 적용 및 STATUS 정보 최신화
        '''
        
        prev_fri=self.get_prev_week_friday(input_date=self.query_date)+timedelta(hours=23)
        mfsr=ManageFSResults(m_what=self.m_what,query_time=prev_fri,var_meta=self.var_meta)
        
        week_before_drop_list=mfsr.get_drop_vars()
        week_before_add_list=mfsr.get_new_vars()['VAR_NAME'].values
        
        fs_default_vars=self.get_default_fs()
        fs_default_vars['USED']=np.where(fs_default_vars['VAR_NAME'].isin(week_before_drop_list),0,fs_default_vars['USED'])
        fs_default_vars['USED']=np.where(fs_default_vars['VAR_NAME'].isin(week_before_add_list),1,fs_default_vars['USED'])
        
        rq_info_whole=self.select_rq
        rq_info_whole=rq_info_whole.rename(columns={'ACTION':'USED'})
        rq_info_replace_dict={row['VAR_NAME']:row['USED'] for idx, row in rq_info_whole.iterrows()}
        
        final_df=fs_default_vars[fs_default_vars['USED']==1].drop('USED',axis=1).merge(rq_info_whole[['VAR_NAME','USED']],how='left',left_on='VAR_NAME',right_on='VAR_NAME').fillna(1)
        final_df['STATUS']=np.where((final_df['USED']=='0')|(final_df['USED']=='-1')|(final_df['USED']==-1)|(final_df['USED']==0),'제거','사용')
        return final_df
    
    def get_updated_fs_with_descr(self):
        '''
        Input:
        없음
        
        Output:
        없음
        
        Process:
        1. self.get_updated_fs() 실행하여 저번주 금요일 기준 최신화된 FS DataFrame 생성 --> final_df
        2. 저번주 금요일자의 drop list와 add list 산출
        3. 리퀘스트 내용 적용 및 STATUS 정보 최신화
        '''        
        
        final_df=self.get_updated_fs()
        final_df['org_var']=[prep.get_org_var_name(c) for c in final_df['VAR_NAME']]
        final_df=final_df.merge(self.var_meta[['VAR_NAME','VAR_DESC']].rename(columns={'VAR_NAME':'VAR_NAME_META'}),how='left',left_on='org_var',right_on='VAR_NAME_META')
        final_df=final_df[['VAR_NAME','VAR_DESC','P2RANKSUM','USED','STATUS']].sort_values('P2RANKSUM').reset_index(drop=True)
        final_df.index=[i+1 for i in final_df.index]
        final_df=final_df.drop('P2RANKSUM',axis=1).reset_index().rename(columns={'index':'순위'})
        return final_df
    
    def get_past_drop_vars_accumulated(self):
        '''
        제거하기로한 변수 목록을 반환하는 함수
        '''

        table=Table(self.rq_info)
        query_time_rq_cmd=Query.from_(self.rq_info).select('VAR_NAME').where(table.FS_DATE<self.select_date).where(table.M_WHAT==self.m_what).where(table.ACTION==-1)
        select_rq=self.run_sql_cmd(query_time_rq_cmd,cmd_type='read')

        return list(select_rq['VAR_NAME'])
    
    @staticmethod
    def change_to_display_columns(df,reverse=False):
        '''
        Streamlit 화면에 맞게 Column 명을 변경하는 (혹은 반대로) 함수
        '''
        to_display_columns_dict={
            'VAR_NAME':'변수명',
            'VAR_DESC' : '변수 상세'
        }
        if reverse==False:
            return df.rename(columns=to_display_columns_dict)
        else:
            to_display_columns_dict_rev={to_display_columns_dict[k]:k for k in to_display_columns_dict}
            return df.rename(columns=to_display_columns_dict_rev)