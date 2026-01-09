## UPDATE_history
# 2023.07.24 : "USDKRW_TREND" 추가
# 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
# -*- coding: utf-8 -*-
import subprocess

def install(name):
    subprocess.call(['pip', 'install', name])

#install('pymssql')

# 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
install('snowflake-connector-python') # SnowFlake 추가

#import pymssql as ps
import time
import pandas as pd
from pypika import Query, Table, Field

# 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
import snowflake.connector

# DataBase 연결 함수
# 해당되는 환경으로 접속한다.
# 첫번째 인자 : 개발계 0, 운영계 1
# 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
# 2024-02-01 : SnowFlake warehouse 변경 AILINKON_WH -> ETC_CDS_DATAIKU_WH
def snowflake_conn(dest):
    try : 
        prd_connection_parameters = {
            "account": "fo51474.ap-northeast-2.privatelink",
            "user": "AILINKON_USER",
            "password": "Ailinkon1!@#",
            "role": "RL_AILINKON_SYS", # optional
            "warehouse": "ETC_CDS_DATAIKU_WH", # optional
            "database": "LGCCDS", # optional
            "schema": "COO_PRD_AILINKON", # optional
        }
        
        dev_connection_parameters = {
            "account": "fo51474.ap-northeast-2.privatelink",
            "user": "AILINKON_USER",
            "password": "Ailinkon1!@#",
            "role": "RL_AILINKON_SYS", # optional
            "warehouse": "ETC_CDS_DATAIKU_WH", # optional
            "database": "LGCCDS", # optional
            "schema": "COO_DEV_AILINKON", # optional
        }

        # 개발계 또는 운영계 정보 확인
        # 개발계 인경우
        # RDBMS 개발환경 정보
        if dest == 0 :
            # 커넥션 처리
            connection_parameters = dev_connection_parameters
            print("snowflake 개발계 환경접속")

        # 운영계 인경우
        # RDBMS 운영환경 정보  
        else :
            # 커넥션 처리
            connection_parameters = prd_connection_parameters
            print("snowflake 운영계 환경접속")

        # Snowflake 커넥션 설정
        db = snowflake.connector.connect(
            user=connection_parameters["user"],
            password=connection_parameters["password"],
            account=connection_parameters["account"],
            warehouse=connection_parameters["warehouse"],
            database=connection_parameters["database"],
            schema=connection_parameters["schema"],
            role=connection_parameters["role"]
        )
        
        print(f"snowflake DB접속성공 : {db}")

        return db
    except Exception as e:
        print(f"snowflake_conn() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1


# DataBase 정보 확인 함수
# Table 정보를 이용하여 해당되는 정보를 가져온다.
# 첫번째 인자 : 개발계 0, 운영계 1
# 두번째 인자 : Table 명 (스키마 "data." 까지 입력한다.) 예:data.tb_chvs_l1_pu_pc_base_fcst_20_top30_scld_h
# 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
def get_snowflake_table_info(table_name,dest) :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("snowflake DB타켓을 확인하세요. 처리불가")
            return False;       
        
        # DB 커넥션 처리
        snowflake_con = snowflake_conn(dest)

        if snowflake_con == -1 :
            print("snowflake DB접속 실패. 확인 바랍니다.")
            return False;  
        
        if dest == 0 :
            table_schema= "COO_DEV_AILINKON"
        else :
            table_schema= "COO_PRD_AILINKON"
        
        s = time.time()
        
        sql_names=f"""
        SELECT COLUMN_NAME, DATA_TYPE
        FROM LGCCDS.INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = '{table_schema}'
          AND TABLE_NAME =  UPPER('{table_name}')
          AND IS_IDENTITY = 'NO'
          AND COLUMN_DEFAULT IS NULL
        ORDER BY ORDINAL_POSITION ASC"""

        snowflake_cur = snowflake_con.cursor()
        # table 의 컬럼명을 추출한다.      
        snowflake_cur.execute(sql_names)
        colnames = snowflake_cur.fetchone()   
        
        temp_col1 = '('
        temp_col2 = '('
        rowcnt = 0
        while colnames:
           # print("컬럼명 : ", colnames[0])
            temp_col1 += colnames[0]
            temp_col1 += ','    

            #if colnames[1].lower() == 'varchar' or colnames[1].lower() == 'char' or colnames[1].lower() == 'text' or colnames[1].lower() == 'nvarchar' or  colnames[1].lower() == 'string' :
            #    temp_col2 += '\'%s\','
            #else :
            
            temp_col2 += '%s,'         
            
            colnames = snowflake_cur.fetchone()
            rowcnt+=1
         
        temp_col1 = temp_col1.rstrip(',')
        temp_col1 += ')'
        
        temp_col2 = temp_col2.rstrip(',')
        temp_col2 += ')' 
        
        snowflake_con.close()
            
        df_list = [temp_col1,temp_col2]
        
        print(f"DB get_snowflake_table_info 소요시간 : [{round(time.time()-s,3)} 초]")
        return df_list
    except Exception as e:
        snowflake_con.close()
        print(f"get_snowflake_table_info() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1

# 데이터 삽입 함수
# 첫번째 인자 : 데이터 프레임 데이터프레임은 저장될 TABLE 구조와 100%동일할것 - 다른 경우 저장이 안됨
# 두번째 인자 : 저장할 테이블 명
# 세번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 저장, 1로 셋팅한 경우 실 운영계 저장
# 네번째 인자 : 한번에 인서트할 갯수 (기본 20개이며, 한개씩하고 싶으면 1로 셋팅) 1~100개 사이 값
def save_data(df, table_name, dest, cnt=20) :
    try :
        #데이터 체크
        if df.shape[0] <= 0 :
            print("데이터를 확인하세요. 처리불가")
            return False;
        
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;       
        
        # 한번에 인서트할 수 체크
        if cnt <=0 or cnt > 100:
            print("한번에 삽입가능한 갯수는 1~100개 사이입니다.")
            return False;   
        
        # DB 커넥션 처리
        # snowflake_table_name = table_tag[table_name] # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_table_name = table_name # 2023-08-11 : SnowFlake 관련 코드 변경 by 이상민

        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        # SnowFlake 저장처리
        # DataFrame을 Snowflake 테이블에 삽입
        # 데이터 타입 및 컬럼명 포맷 정보 가져오기
        infos= get_snowflake_table_info(snowflake_table_name, dest) 
        column_info = infos[0]
        temp_col =infos[1]
        
        # 인자
        #print(f"[한번에 삽입할 수 : {cnt}]\n[Insert 할 전체 데이터 row 수 : {df.shape[0]}]\n[Table Column 수 : {rowcnt}]") 
        print(f"[{snowflake_table_name} 컬럼 정보1 : {column_info}") 
        print(f"[{snowflake_table_name} 컬럼 정보2 : {temp_col}")   
        
        # 숫자형인경우 NULL값을 0으로 치환
        for column_name in df.columns:
            if pd.api.types.is_numeric_dtype(df[column_name]):
                df[column_name].fillna(0, inplace=True)
        
        # NaN 값 제거, RDBMS에서는 NaN 값 처리 안됨
        df = df.fillna('')
           
        # SnowFlake 저장처리
        # DataFrame을 Snowflake 테이블에 삽입
        s = time.time()
        snowflake_con = snowflake_conn(dest)
        snowflake_cursor = snowflake_con.cursor()

        # 데이터를 10,000건씩 묶어서 테이블에 삽입
        batch_size = 10000
        for i in range(0, len(df), batch_size):
            chunk = df[i:i + batch_size]
            records = [tuple(record) for record in chunk.to_records(index=False)]
            query = f"insert into {snowflake_table_name} {column_info} values {temp_col}"
            snowflake_cursor.executemany(query, records)
            
        # 변경 사항 커밋
        snowflake_con.commit()

        # 커넥션 종료
        snowflake_con.close()
        
        print(f"Snowflake DB Insert Row 수 및 소요시간 : [{df.shape[0]} row] [{round(time.time()-s,3)} 초]")
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        
        return True
    except Exception as e:
        
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_con.rollback()
        snowflake_con.close()
        
        print(f"save_data() 오류발생함 Skip 처리 : {e}")
        return -1

# 데이터 조회 함수    
# 첫번째 인자 : 조회할 테이블 명
# 두번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 처리, 1로 셋팅한 경우 실 운영계 처리
# 세번째 인자 : 조회시 BETWEEN 조건을 적용할 필드명 -  between_field_nm = 'UPDATE_DATE'
#             * between_field_nm 필드명 입력시 네번째 인자(**kwargs에 'DATE_START', 'DATE_END' 명을 가진 BETWEEN 조건이 존재하여아함)
# 네번째 인자 : 조회할 조건을 입력 - **kwargs = FIELD_NM = 'PRO', FIELD_NUM = 123, DATE_START = '2022-01-01', DATE_END = '2022-02-26'
def select_data(table_name, dest, between_field_nm='', **kwargs) :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;
        
        # DB 커넥션 처리
        # snowflake_table_name = table_tag[table_name] # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_table_name = table_name # 2023-08-11 : SnowFlake 관련 코드 변경 by 이상민
       
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        # SnowFlake 저장처리
        # DataFrame을 Snowflake 테이블에 삽입
        s = time.time()
        tb = Table(snowflake_table_name)
        if(len(kwargs)==0) & (len(between_field_nm)==0):
            query = Query.from_(tb).select('*')
            print(query)
        else:
            if (len(between_field_nm)!=0) & (('DATE_START' in kwargs.keys()) & ('DATE_END' in kwargs.keys())):
                query = Query.from_(tb).select('*')
                query = query.where(Field(between_field_nm)[kwargs['DATE_START']:kwargs['DATE_END']])
                for key,value in zip(kwargs.keys(), kwargs.values()):
                    if key not in ['DATE_START', 'DATE_END']:
                        query = query.where(Field(key) == value)
            elif (len(between_field_nm)==0) & (('DATE_START' not in kwargs.keys()) & ('DATE_END' not in kwargs.keys())):
                query = Query.from_(tb).select('*')
                for key,value in zip(kwargs.keys(), kwargs.values()):
                    if key not in ['DATE_START', 'DATE_END']:
                        query = query.where(Field(key) == value)
            else: 
                print("조회할 날짜 범위 및 대상을 확인하세요. 처리불가")
                return False;
            
        snowflake_con = snowflake_conn(dest)
        
        snowflake_cursor = snowflake_con.cursor()

        # DataFrame을 테이블에 삽입
        snowflake_cursor.execute(str(query).replace("\"",""))
        # 쿼리 결과 가져오기
        columns = [col[0] for col in snowflake_cursor.description]
        snowflake_df = pd.DataFrame(snowflake_cursor.fetchall(), columns=columns)

        # 커넥션 종료
        snowflake_con.close()
        
        for c in snowflake_df.columns:
            if c == 'UPDATE_DATE' or c == 'UPDATE_DT':
                continue
            try:
                snowflake_df.loc[:,c] = pd.to_numeric(snowflake_df.loc[:,c]) 
            except:
                continue
        print(f"Snowflake DB select Row 수 및 소요시간 : [{round(time.time()-s,3)} 초]")
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        return snowflake_df # 추후 주석 풀것
        
        #return df
    except Exception as e:
        
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_con.close()
        
        print(f"select_data() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1

# 테이블 초기화 Truncate 함수 (데이터 전부 한번에 삭제처리)
# 첫번째 인자 : Truncate 테이블 명
# 세번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 처리, 1로 셋팅한 경우 실 운영계 처리
def truncate_data(table_name, dest) :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;       
        
        # DB 커넥션 처리
        # snowflake_table_name = table_tag[table_name] # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_table_name = table_name # 2023-08-11 : SnowFlake 관련 코드 변경 by 이상민

        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        # SnowFlake 저장처리
        # DataFrame을 Snowflake 테이블에 삽입
        s = time.time()
        snowflake_con = snowflake_conn(dest)
        
        snowflake_cursor = snowflake_con.cursor()

        # DataFrame을 테이블에 삽입
        truncate_query = f"truncate table {snowflake_table_name}"
        snowflake_cursor.execute(truncate_query)

        # 변경 사항 커밋
        snowflake_con.commit()

        # 커넥션 종료
        snowflake_con.close()
        print(f"Snwoflake DB truncate 소요시간 : [{round(time.time()-s,3)} 초]")
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        
        return True
    except Exception as e:

        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_con.rollback()
        snowflake_con.close()
        
        print(f"truncate() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1


# 데이터 수정 함수
# 첫번째 인자 : 수정할 테이블 명
# 두번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 처리, 1로 셋팅한 경우 실 운영계 처리
# 세번째 인자(dictionary) : 수정할 데이터 예: set_dict = {'NEW_DESC' : 123, 'NEWS_HEAD' : '수정테스트입니다.'}
# 네번째 인자(dictionary) : 조건절을 입력 예: cond_dict = {'PRED_DATE' : '2018-05-01', 'TARGET_DATE' : '2018-05-02', 'DATE_START' : '2022-01-01', 'DATE_END' : '2022-02-26'}
# 다섯번째 인자 : 수정시 BETWEEN 조건을 적용할 필드명 -  between_field_nm = 'UPDATE_DATE'
#                * between_field_nm 필드명 입력시 네번째 인자(**kwargs에 'DATE_START', 'DATE_END' 명을 가진 BETWEEN 조건이 존재하여아함)
def update_data(table_name, dest, set_dict, cond_dict, between_field_nm='') :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;       
        
         # dictionary 키 수량 체크
        if len(set_dict) <=0 :
            print("수정 데이터를 확인하세요. 처리불가")
            return False;
        
        # dictionary 키 수량 체크
        if len(cond_dict) <=0 :
            print("조건절을 확인하세요. 처리불가")
            return False;   
        
        # DB 커넥션 처리
        # snowflake_table_name = table_tag[table_name] # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_table_name = table_name # 2023-08-11 : SnowFlake 관련 코드 변경 by 이상민

        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        # SnowFlake 저장처리
        # DataFrame을 Snowflake 테이블에 삽입
        tb = Table(snowflake_table_name)
        if(len(cond_dict)==0) & (len(between_field_nm)==0):
            print("조건절을 확인하세요. 처리불가")
            return False;   
        else:
            if (len(between_field_nm)!=0) & (('DATE_START' in cond_dict.keys()) & ('DATE_END' in cond_dict.keys())):
                query = tb.update()
                for key,value in zip(set_dict.keys(), set_dict.values()):
                    query = query.set(Field(key), value)
                query = query.where(Field(between_field_nm)[cond_dict['DATE_START']:cond_dict['DATE_END']])
                for key,value in zip(cond_dict.keys(), cond_dict.values()):
                    if key not in ['DATE_START', 'DATE_END']:
                        query = query.where(Field(key) == value)
            elif (len(between_field_nm)==0) & (('DATE_START' not in cond_dict.keys()) & ('DATE_END' not in cond_dict.keys())):
                query = tb.update()
                for key,value in zip(set_dict.keys(), set_dict.values()):
                    query = query.set(Field(key), value)
                for key,value in zip(cond_dict.keys(), cond_dict.values()):
                    if key not in ['DATE_START', 'DATE_END']:
                        query = query.where(Field(key) == value)
            else: 
                print("조회할 날짜 범위 및 대상을 확인하세요. 처리불가")
                return False;
            
        s = time.time()
        
        snowflake_con = snowflake_conn(dest)
        
        snowflake_cursor = snowflake_con.cursor()

        # DataFrame을 테이블에 삽입
        snowflake_cursor.execute(str(query).replace("\"",""))
        delcnt = snowflake_cursor.rowcount
        
        # 변경 사항 커밋
        snowflake_con.commit()

        # 커넥션 종료
        snowflake_con.close()
        
        print(f"SnowFlake DB update Row 수 및 소요시간 : [{delcnt} row] [{round(time.time()-s,3)} 초]")
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        
        return True
    except Exception as e:
        
        # 2023-08-02 : SnowFlake 관련 코드 추가 by 이상구
        snowflake_con.rollback()
        snowflake_con.close()
        
        print(f"update_data() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1